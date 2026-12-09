#!/usr/bin/env python3
"""V2 CPU audit: exact V1 screens, broad support, and aggregate-only public outputs."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from itertools import combinations, permutations
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq

from dataset_integrity import audit_dataset
from verify_dataset import (COLORS, COLLECTION_CONFIG, EVAL_CONFIG, OBJECTS, csv_rows,
    download, inspect_config, make_specs, make_subset, read_factors,
    resolve_training_ids, run_command, sha256, summarize, write_json)

REPO = "pai26-group6/toyblocks-v2"
REVISION = "cd28ac1bab4948c3e8f6da11c0debd7835a9ff94"
WIDE = {"x": [3.20, 3.55], "y": [.68, 1.00]}
GRID = (7, 8)
MINIMUM = 3
PUBLIC_SPECS = [Path("specs/data_verification") / f"{x}.ttl" for x in
                ("object_pose", "image_augmentation", "object_property")]


def wide_statistics(xy, bounds=WIDE, bins=GRID, minimum=MINIMUM):
    xy = np.asarray(xy, dtype=float)
    edges = [np.linspace(*bounds[axis], n+1) for axis, n in zip(("x", "y"), bins)]
    counts = np.histogram2d(xy[:, 0], xy[:, 1], bins=edges)[0].astype(int)
    inside = np.all((xy >= [bounds["x"][0], bounds["y"][0]]) & (xy <= [bounds["x"][1], bounds["y"][1]]), axis=1)
    tolerance = 1e-6
    inside_tol = np.all((xy >= np.array([bounds["x"][0], bounds["y"][0]])-tolerance)
                        & (xy <= np.array([bounds["x"][1], bounds["y"][1]])+tolerance), axis=1)
    area = float(np.prod([edge[1]-edge[0] for edge in edges]))
    expected = int(inside.sum()) / counts.size
    probs = counts[counts > 0] / max(1, counts.sum())
    normalized_entropy = float(-(probs*np.log(probs)).sum()/np.log(counts.size))
    top = np.argsort(counts.ravel())[::-1][:5]
    return {"bounds": bounds, "bins_x_y": list(bins), "cell_size_m": [float(e[1]-e[0]) for e in edges],
        "minimum": minimum, "counts_x_y": counts.tolist(), "inside": int(inside.sum()),
        "outside": int((~inside).sum()), "outside_beyond_1um": int((~inside_tol).sum()),
        "empty": int((counts == 0).sum()), "insufficient_nonempty": int(((counts > 0) & (counts < minimum)).sum()),
        "covered": int((counts >= minimum).sum()), "cells": int(counts.size),
        "count_min": int(counts.min()), "count_max": int(counts.max()),
        "uniform_mean_reference": expected, "occupancy_cv": float(counts.std()/expected) if expected else None,
        "normalized_occupancy_entropy": normalized_entropy,
        "density_episodes_per_m2_x_y": (counts/area).tolist(),
        "top_cells": [{"i": int(k//bins[1]), "j": int(k%bins[1]), "episodes": int(counts.ravel()[k]),
                       "ratio_to_uniform_mean": float(counts.ravel()[k]/expected) if expected else None} for k in top],
        "interpretation": "Descriptive equal-area reference; conditional separation and successful-only retention need not yield uniform marginals. No uniformity p-value or causal inference."}


def order_counts(layouts, axis, tolerance=1e-6):
    result = Counter()
    for layout in layouts:
        order = np.argsort(layout[:, axis], kind="stable")
        if np.any(np.diff(layout[order, axis]) <= tolerance):
            result["tie_within_1um"] += 1
        else:
            result[" < ".join(OBJECTS[j] for j in order)] += 1
    return dict(result)


def extra_statistics(rows, official):
    layouts = np.array([[r[f"object_position.{o}"][:2] for o in OBJECTS] for r in rows])
    wide = {o: wide_statistics(layouts[:, j]) for j, o in enumerate(OBJECTS)}
    distances = {}
    for a, b in combinations(range(3), 2):
        d = np.linalg.norm(layouts[:, a]-layouts[:, b], axis=1)
        distances[f"{OBJECTS[a]}--{OBJECTS[b]}"] = {
            "min_m": float(d.min()), "median_m": float(np.median(d)), "max_m": float(d.max()),
            "below_8cm_strict": int((d < .08).sum()), "below_8cm_beyond_1um": int((d < .08-1e-6).sum())}
    gaps = np.sqrt(((layouts[:, None]-layouts[None, :])**2).sum(axis=3)).max(axis=2)
    np.fill_diagonal(gaps, np.inf)
    nearest = gaps.min(axis=1)
    relative = (layouts[:, [0, 2]]-layouts[:, [1]]).reshape(len(rows), -1)
    joint_orders = Counter()
    for layout in layouts:
        x, y = (next(iter(order_counts(layout[None], axis))) for axis in (0, 1))
        joint_orders[f"X: {x}; Y: {y}"] += 1
    zs = {o: np.array([r[f"object_position.{o}"][2] for r in rows]) for o in OBJECTS}
    all_official = np.ones(len(rows), dtype=bool)
    for j, o in enumerate(OBJECTS):
        rg = official["absolute_xy_ranges"][o]
        all_official &= np.all((layouts[:, j] >= [rg["x"][0], rg["y"][0]])
                               & (layouts[:, j] <= [rg["x"][1], rg["y"][1]]), axis=1)
    exact = len(np.unique(layouts.reshape(len(rows), -1), axis=0))
    return {"wide": wide, "pairwise": distances, "orders": {a: order_counts(layouts, i) for i, a in enumerate(("x", "y"))},
        "initial_z": {o: {"min": float(v.min()), "median": float(np.median(v)), "max": float(v.max()),
                          "std": float(v.std()), "unique": int(len(np.unique(v)))} for o, v in zs.items()},
        "joint_layouts": {"exact_unique": exact, "exact_duplicate_count": len(rows)-exact,
            **{f"rounded_{size:g}m_unique": int(len(np.unique(np.round(layouts.reshape(len(rows), -1)/size), axis=0))) for size in (.001, .01, .02)}},
        "relative_layouts_blue_origin": {f"rounded_{size:g}m_unique": int(len(np.unique(np.round(relative/size), axis=0))) for size in (.001, .01, .02)},
        "joint_xy_orderings": dict(joint_orders),
        "nearest_other_joint_layout_max_block_gap_m": {"min": float(nearest.min()) if len(rows)>1 else None, "median": float(np.median(nearest)) if len(rows)>1 else None,
                    "max": float(nearest.max()) if len(rows)>1 else None, "within_2cm": int((nearest <= .02).sum()),
                    "note": "One actual joint layout, all three blocks simultaneously; descriptive and sample-size dependent."},
        "all_three_inside_public_rectangles": int(all_official.sum())}


def read_v1_rows(path):
    rows = []
    for entry in csv.DictReader(Path(path).open()):
        row = {"episode_index": int(entry["episode_index"]), "instruction": entry["instruction"],
               "training": entry["training"].lower() == "true"}
        for prefix, objects, width in (("object_position", OBJECTS, 3), ("object_color", OBJECTS, 3), ("lighting", ("rect_light",), 2)):
            for obj in objects:
                row[f"{prefix}.{obj}"] = [float(entry[f"{prefix}.{obj}.{i}"]) for i in range(width)]
        rows.append(row)
    return rows


def reported_stages(card, rows):
    pattern = r"^\|\s*(s\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)[–-](\d+)\s*\|\s*(\d+)\s*\|"
    stages = []; seen = set()
    for match in re.finditer(pattern, card, re.MULTILINE):
        stage, seed, low, high, count = match.groups(); low, high, count = map(int, (low, high, count))
        indices = set(range(low, high+1))
        if seen & indices or len(indices) != count: raise ValueError("Dataset card stage map overlaps or has incorrect counts")
        seen |= indices
        selected = [r for r in rows if r["episode_index"] in indices]
        if len(selected) != count: raise ValueError("Card stage mapping disagrees with observed episode IDs")
        entry = {"stage_as_reported": stage, "seed_as_reported": int(seed), "episode_min": low, "episode_max": high,
                 "observed_episodes": len(selected), "name_form": sum("bridge" in r["instruction"] for r in selected)}
        entry["color_form"] = len(selected)-entry["name_form"]
        for obj in OBJECTS:
            xy = np.array([r[f"object_position.{obj}"][:2] for r in selected])
            entry[f"{obj}_mean_x"], entry[f"{obj}_mean_y"] = map(float, xy.mean(axis=0))
        stages.append(entry)
    if stages and seen != {r["episode_index"] for r in rows}: raise ValueError("Stage map does not cover the dataset")
    return stages


def verify_screens(root, out, specs, name):
    cache = Path(".cache/verification/v2")
    cache.mkdir(parents=True, exist_ok=True)
    run_command([sys.executable, "scripts/store.py", "ingest", "--dataset", root, "--stores", cache / "stores", "--name", name,
                 "--task", "HCIS-ToyBlocksCollection-SingleArm-v0"], cache / f"{name}_ingest.txt")
    raw = cache / f"{name}_verification.json"
    code = run_command([sys.executable, "scripts/store.py", "verify", "--store", cache / "stores" / name,
                        "--spec", *specs, "--format", "text", "--no-figures", "--json", raw], cache / f"{name}_verification.txt", allowed=(0, 1))
    result = json.loads(raw.read_text())
    if any(c["errors"] for c in result["checks"]): raise RuntimeError(f"Official verifier execution errors; see {raw}")
    # Export aggregate results only. Full episode facts and verbose warnings stay ignored.
    compact = {"passed": result["passed"], "exit_code": code, "checks": [
        {"spec": c["spec"], "num_episodes": c["num_episodes"], "passed": c["passed"], "errors": c["errors"],
         "violations": len(c["violations"]), "warnings": len(c["warnings"]),
         "axes": [{"axis": a["axis"], "coverage": a["coverage"]} for a in c["axes"]]} for c in result["checks"]],
         "raw_result_sha256": sha256(raw), "raw_results_location": "ignored .cache/verification/v2; not a public artifact"}
    write_json(out / f"{name}_verification.json", compact)
    return compact


def plots(out, v1, v2, metrics, config):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True, constrained_layout=True)
    for ax, obj in zip(axes, OBJECTS):
        for rows, label, color, size in ((v1, f"V1 n={len(v1)}", "#777", 12), (v2, f"V2 n={len(v2)}", COLORS[obj], 9)):
            xy = np.array([r[f"object_position.{obj}"][:2] for r in rows]);ax.scatter(*xy.T, s=size, alpha=.55, color=color, label=label)
        rg = config["absolute_xy_ranges"][obj];x,y=rg["x"],rg["y"]
        ax.add_patch(Rectangle((x[0],y[0]),x[1]-x[0],y[1]-y[0],fill=False,color="black",lw=1.5,label="Public eval rectangle"))
        ax.set(title=obj,xlabel="Initial X (m)",ylabel="Initial Y (m)",xlim=(3.18,3.57),ylim=(.66,1.02),aspect="equal")
        ax.grid(alpha=.15)
    axes[0].legend(fontsize=7)
    fig.savefig(out/"v1_v2_initial_xy.png",dpi=160);plt.close(fig)
    for kind, filename, shape in (("wide", "wide_xy_coverage.png", GRID), ("official", "official_xy_coverage.png", (3,3))):
        fig, axes = plt.subplots(1,3,figsize=(12,4.5),constrained_layout=True)
        matrices=[]
        for obj in OBJECTS:
            matrices.append(np.array(metrics["v2"]["extra"]["wide"][obj]["counts_x_y"] if kind=="wide" else metrics["v2"]["official"]["objects"][obj]["eval_grid_counts_x_y"]))
        vmax=max(3,max(int(m.max()) for m in matrices))
        for ax,obj,m in zip(axes,OBJECTS,matrices):
            rg=WIDE if kind=="wide" else config["absolute_xy_ranges"][obj]
            x,y=np.linspace(*rg["x"],shape[0]+1),np.linspace(*rg["y"],shape[1]+1)
            im=ax.pcolormesh(x,y,m.T,cmap="viridis",vmin=0,vmax=vmax,edgecolors="white",linewidth=.5)
            for i in range(shape[0]):
                for j in range(shape[1]):
                    ax.text((x[i]+x[i+1])/2,(y[j]+y[j+1])/2,str(m[i,j]),ha="center",va="center",fontsize=7,color="white" if m[i,j]<vmax*.6 else "black")
                    if m[i,j]<3:ax.add_patch(Rectangle((x[i],y[j]),x[i+1]-x[i],y[j+1]-y[j],fill=False,edgecolor="#e76f51",lw=1.6))
            ax.set(title=f"{obj}: {(m>=3).sum()}/{m.size} cells ≥3",xlabel="X (m)",ylabel="Y (m)",aspect="equal")
        fig.colorbar(im,ax=axes,label="Episodes; outlined cells have fewer than 3")
        fig.suptitle("V2 broad-area screen (5 × 4 cm cells)" if kind=="wide" else "V2 on unchanged V1 public-position screen (2 × 2 cm cells)")
        fig.savefig(out/filename,dpi=160);plt.close(fig)
    fig, axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for ax,rows,label in zip(axes[:2],(v1,v2),("V1","V2")):
        xy=np.array([[r[f"object_position.{o}"][:2] for o in OBJECTS] for r in rows])
        for j,obj in enumerate(OBJECTS):
            delta=xy[:,j]-xy[:,1];ax.scatter(*delta.T,s=8,alpha=.5,color=COLORS[obj],label=obj)
        ax.set(title=f"{label}: positions relative to blue",xlabel="Relative X (m)",ylabel="Relative Y (m)",xlim=(-.36,.36),ylim=(-.34,.34),aspect="equal");ax.legend(fontsize=7)
    labels=[" < ".join(p) for p in permutations(OBJECTS)]
    for offset,label in ((-.2,"v1"),(.2,"v2")):
        counts=metrics[label]["extra"]["orders"]["x"];n=len(v1 if label=="v1" else v2)
        axes[2].barh(np.arange(6)+offset,[counts.get(k,0)/n for k in labels],height=.38,label=label.upper())
    axes[2].set(yticks=range(6),yticklabels=[k.replace("_block","").replace(" < ","–") for k in labels],xlabel="Fraction of episodes",title="X ordering (all 6 permutations)");axes[2].legend(fontsize=8)
    fig.savefig(out/"relative_layout_comparison.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    for rows,label,color in ((v1,"V1","#777"),(v2,"V2","#2874a6")):
        light=np.array([r['lighting.rect_light'] for r in rows]);axes[0].scatter(*light.T,s=8,alpha=.5,color=color,label=label)
    axes[0].set(xlabel="Intensity",ylabel="Temperature (K)",title="Recorded lighting");axes[0].legend(fontsize=8)
    m=np.array(metrics['v2']['official']['lighting']['grid_counts_intensity_temperature'])
    axes[1].imshow(m.T,origin="lower",cmap="viridis")
    for i in range(3):
        for j in range(3):axes[1].text(i,j,str(m[i,j]),ha="center",va="center",color="white")
    axes[1].set(xlabel="Intensity bin",ylabel="Temperature bin",title="V2 lighting: episodes per cell")
    for index,(rows,label) in enumerate(((v1,"V1"),(v2,"V2"))):
        counts=[sum(phrase in r['instruction'] for r in rows) for phrase in ("bridge","green object")]
        bars=axes[2].bar(np.arange(2)+index*.35,np.array(counts)/len(rows),.35,label=label)
        axes[2].bar_label(bars,labels=[str(n) for n in counts])
    axes[2].set(xticks=[.175,1.175],xticklabels=["Name","Color"],ylabel="Fraction; labels are episode counts",ylim=(0,.7),title="Instruction forms");axes[2].legend(fontsize=8)
    fig.savefig(out/"lighting_instructions.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for rows,label,style in ((v1,"V1","--"),(v2,"V2","-")):
        layouts=np.array([[r[f"object_position.{o}"] for o in OBJECTS] for r in rows])
        for (a,b),color in zip(combinations(range(3),2),("#239b56","#2874a6","#c0392b")):
            d=np.sort(np.linalg.norm(layouts[:,a,:2]-layouts[:,b,:2],axis=1));axes[0].plot(d,np.arange(1,len(d)+1)/len(d),style,color=color,label=f"{label} {OBJECTS[a][:3]}–{OBJECTS[b][:3]}")
        for j,obj in enumerate(OBJECTS):
            z=np.sort(layouts[:,j,2]);axes[1].plot(z,np.arange(1,len(z)+1)/len(z),style,color=COLORS[obj],label=f"{label} {obj}")
    axes[0].axvline(.08,color="black",lw=.8);axes[0].set(xlabel="Initial pairwise XY distance (m)",ylabel="Empirical CDF",title="8 cm line is a root-distance reference");axes[0].legend(fontsize=7)
    axes[1].set(xlabel="Recorded initial Z (m)",ylabel="Empirical CDF",title="Height; no orientation inference");axes[1].legend(fontsize=7)
    fig.savefig(out/"initial_z_and_distances.png",dpi=160);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',default=REPO);parser.add_argument('--revision',default=REVISION)
    parser.add_argument('--dataset',type=Path,default=Path('datasets/pai26-group6/toyblocks-v2'))
    parser.add_argument('--output',type=Path,default=Path('reports/data_verification/v2'))
    parser.add_argument('--source-manifest',type=Path,help='JSON file records from a pinned download; defaults to the saved output manifest')
    parser.add_argument('--download',action='store_true');parser.add_argument('--authenticated',action='store_true')
    parser.add_argument('--training-ids',type=Path,help='Only supply actual, explicitly selected policy training IDs')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    if args.download:
        args.revision,names=download(args.repo,args.revision,args.dataset,args.authenticated)
        from huggingface_hub import HfApi
        info=HfApi(token=None if args.authenticated else False).dataset_info(args.repo,revision=args.revision,files_metadata=True)
        by_name={s.rfilename:s for s in info.siblings}
        records=[]
        for name in names:
            p=args.dataset/name;expected=getattr(by_name[name].lfs,'sha256',None) if by_name[name].lfs else None
            digest=sha256(p)
            if expected and digest!=expected:raise ValueError('Hub LFS checksum mismatch: '+name)
            records.append({'path':name,'bytes':p.stat().st_size,'sha256':digest,'hub_lfs_sha256':expected})
    else:
        source=args.source_manifest or out/'download_manifest.json'
        document=json.loads(source.read_text())
        if isinstance(document,dict):
            if document['repo']!=args.repo or document['revision']!=args.revision:raise ValueError('Pinned source manifest mismatch')
            records=document['files']
        else:records=document
    for item in records:
        p=args.dataset/item['path']
        if p.stat().st_size!=item['bytes'] or sha256(p)!=item['sha256']:raise ValueError('Snapshot file changed: '+item['path'])
    actual={str(p.relative_to(args.dataset)) for p in (args.dataset/'data').rglob('*.parquet')}
    expected={r['path'] for r in records if r['path'].startswith('data/')}
    if actual!=expected:raise ValueError('Unmanifested/stale data shard')
    write_json(out/'download_manifest.json',{'repo':args.repo,'revision':args.revision,'files':records,'videos_downloaded':False,'checkpoints_downloaded':False})
    audit=audit_dataset(args.dataset);write_json(out/'integrity.json',audit)
    if not audit['passed']:raise RuntimeError('Dataset integrity failed; inspect integrity.json')
    info,table,rows,frame_counts=read_factors(args.dataset)
    config=inspect_config(EVAL_CONFIG)
    v1=read_v1_rows('reports/data_verification/v1/episode_factors.csv')
    v1train=[r for r in v1 if r['training']]
    metrics={label:{'official':summarize(group,config),'extra':extra_statistics(group,config)} for label,group in [('v1',v1),('v1_train',v1train),('v2',rows)]}
    ids=resolve_training_ids(args.repo,json.loads(args.training_ids.read_text()) if args.training_ids else None,full_only=False)
    groups=[('full',args.dataset)]
    if ids is not None:
        subset=Path('datasets/verification_views')/(args.dataset.name+'-train')
        make_subset(args.dataset,subset,table,ids,info)
        selected=[r for r in rows if r['episode_index'] in ids]
        metrics['v2_train']={'official':summarize(selected,config),'extra':extra_statistics(selected,config)};groups.append(('train',subset))
    write_json(out/'metrics.json',metrics)
    card=(args.dataset/'README.md').read_text()
    stages=reported_stages(card,rows);csv_rows(out/'stage_summary.csv',stages)
    write_json(out/'configuration_evidence.json',{
        'dataset_card':{'revision':args.revision,'sha256':sha256(args.dataset/'README.md'),
            'reported_region':WIDE,'reported_yaw_offset_degrees':[-45,45],'reported_min_root_separation_m':.08,
            'reported_attempts':575,'reported_successes':420,'reported_stages':len(stages),
            'status':'Uploader declarations; source collector/configuration and original logs not included'},
        'repository_collection_reference':inspect_config(COLLECTION_CONFIG),
        'actual_v2_collector_source':'Unavailable in dataset upload and inspected repository branches; checked-in collection config is V1',
        'coordinate_frame':'Repository recorder writes env-local positions; uploader calls bounds world-frame. Observed numeric ranges can be compared; V2 collector transform provenance is unavailable.',
        'split':{'hf_storage_splits':info.get('splits'),'actual_training_ids':ids,'actual_validation_ids':None,
                 'status':'Explicit training IDs supplied' if ids is not None else 'Unknown policy split. Card holdout example is a suggestion, not an actual split.'},
        'public_evaluation_config_sha256':sha256(EVAL_CONFIG)})
    write_json(out/'rotation_availability.json',{'available':bool(audit['orientation_fields']),'fields':audit['orientation_fields'],
        'reported_randomization':'Dataset card: yaw offsets +/-45 degrees',
        'convention_evidence':'Repository recorder describes internal root poses as [x,y,z,qw,qx,qy,qz] but keeps only XYZ. No object quaternion is present in V2 schema.',
        'verified_rotation_diversity':False,'symmetry_analysis':'Unverifiable without orientations, local axes and verified geometry/texture symmetries. Robot joint state is not an object quaternion; initial Z is not a rotation proxy.'})
    wide_config=dict(config);wide_config['absolute_xy_ranges']={o:WIDE for o in OBJECTS}
    make_specs(out/'specs',wide_config,pose_name='object_pose_wide',include_other_axes=False,bins=GRID,minimum=MINIMUM)
    specs=[*PUBLIC_SPECS,out/'specs/object_pose_wide.ttl']
    statuses={label:verify_screens(root,out,specs,f'{args.dataset.name}-{label}') for label,root in groups}
    summary=[];cells=[]
    for version,data in metrics.items():
        n=data['official']['episodes'];extra=data['extra']
        for obj,d in data['official']['objects'].items():
            counts=np.array(d['eval_grid_counts_x_y']);w=extra['wide'][obj]
            summary.append({'dataset':version,'episodes':n,'object':obj,'x_min':d['min_xy'][0],'x_max':d['max_xy'][0],
                'y_min':d['min_xy'][1],'y_max':d['max_xy'][1],'public_inside':d['inside_eval_range'],
                'public_empty':int((counts==0).sum()),'public_insufficient_nonempty':int(((counts>0)&(counts<3)).sum()),'public_covered':int((counts>=3).sum()),
                'wide_empty':w['empty'],'wide_insufficient_nonempty':w['insufficient_nonempty'],'wide_covered':w['covered'],'wide_outside':w['outside'],
                'initial_z_min':extra['initial_z'][obj]['min'],'initial_z_max':extra['initial_z'][obj]['max']})
            if version=='v2':
                for region,m,rg,bins in [('public',counts,config['absolute_xy_ranges'][obj],(3,3)),('wide',np.array(w['counts_x_y']),WIDE,GRID)]:
                    x,y=np.linspace(*rg['x'],bins[0]+1),np.linspace(*rg['y'],bins[1]+1)
                    for i in range(bins[0]):
                        for j in range(bins[1]):cells.append({'region':region,'object':obj,'i':i,'j':j,'x_min':x[i],'x_max':x[i+1],'y_min':y[j],'y_max':y[j+1],
                            'episodes':int(m[i,j]),'minimum':3,'deficit':int(max(0,3-m[i,j])),'density_episodes_per_m2':float(m[i,j]/((x[i+1]-x[i])*(y[j+1]-y[j])))})
    csv_rows(out/'v1_v2_summary.csv',summary);csv_rows(out/'cell_coverage.csv',cells)
    plots(out/'figures',v1,rows,metrics,config)
    git=['git','--no-optional-locks','-c','core.fsmonitor=false']
    write_json(out/'manifest.json',{'generated_utc':datetime.now(timezone.utc).isoformat(),'repo':args.repo,'revision':args.revision,
        'git_commit':subprocess.check_output([*git,'rev-parse','HEAD'],text=True).strip(),
        'branch':subprocess.check_output([*git,'branch','--show-current'],text=True).strip(),
        'input_files':records,'input_bytes':sum(r['bytes'] for r in records),
        'baseline_v1_revision':json.loads(Path('reports/data_verification/v1/manifest.json').read_text())['revision'],
        'baseline_factor_sha256':sha256('reports/data_verification/v1/episode_factors.csv'),
        'actual_training_ids':ids,'actual_validation_ids':None,'full_dataset_only':ids is None,
        'official_specs_sha256':{str(p):sha256(p) for p in PUBLIC_SPECS},
        'workflow_sha256':{str(p):sha256(p) for p in [Path(__file__).resolve().relative_to(Path.cwd().resolve()),Path('scripts/verification/dataset_integrity.py'),Path('scripts/verification/verify_dataset.py'),Path('scripts/verification/validate_v2.py'),Path('scripts/verification/requirements.lock')]},
        'wide_screen':{'bounds':WIDE,'bins':GRID,'minimum':MINIMUM,'rationale':f'5 x 4 cm cells give 56 equal-area cells per object. {len(rows)}/56={len(rows)/56:g} mean reference; minimum 3 is a coarse occupancy screen, not a learning guarantee. Bounds declared before inspecting distributions.'},
        'screens':{k:{'passed':v['passed'],'exit_code':v['exit_code']} for k,v in statuses.items()},
        'privacy':'Public outputs are aggregate metrics, figures and specifications. Raw metadata/Parquet and per-episode RDF facts/verbose verifier output remain ignored. No evaluation logs or private-test data accessed.'})
    print(json.dumps({'episodes':len(rows),'frames':len(table),'actual_split':'not supplied' if ids is None else 'explicit IDs',
        'public_cells_covered':{o:metrics['v2']['official']['objects'][o]['covered_cells_at_3'] for o in OBJECTS},
        'wide_cells_covered':{o:metrics['v2']['extra']['wide'][o]['covered'] for o in OBJECTS}},indent=2))


if __name__=='__main__':main()
