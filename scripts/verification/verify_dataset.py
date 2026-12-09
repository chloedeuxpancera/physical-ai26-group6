#!/usr/bin/env python3
"""CPU-only verification workflow. Run from the repository root; no simulator imports.

Download is anonymous unless --authenticated is explicitly supplied. Local verification
never needs a token. V2/V3 can use --repo, --revision and --training-ids.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/verification/matplotlib").resolve()))
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

OBJECTS = ("green_block", "blue_block", "red_block")
COLORS = {"green_block": "#239b56", "blue_block": "#2874a6", "red_block": "#c0392b"}
V1_REVISION = "2ff1b2828562881fa210df36388b948af655494b"
EVAL_CONFIG = Path("eval/toy_blocks_collection_eval.py")
COLLECTION_CONFIG = Path("packages/simulator/src/simulator/tasks/toy_blocks_collection/toy_blocks_collection_env_cfg.py")
FACTOR_PREFIXES = ("object_position.", "lighting.", "object_color.")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def csv_rows(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def inspect_config(path):
    """Extract literal task settings from AST without importing Isaac, torch or gym."""
    tree = ast.parse(Path(path).read_text())
    result = {"path": str(path), "sha256": sha256(path), "initial_positions": {}}
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            key = node.target.id
            if key in (*OBJECTS, "storage_box") and isinstance(node.value, ast.Call):
                init = next(k.value for k in node.value.keywords if k.arg == "init_state")
                result["initial_positions"][key] = list(ast.literal_eval(next(k.value for k in init.keywords if k.arg == "pos")))
            if key in ("reference_weights", "object_references", "task_description_template"):
                result[key] = ast.literal_eval(node.value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "randomize_objects_apart":
                result["position_randomization"] = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
            if node.func.id == "randomize_light_conditions":
                result["lighting"] = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
    result["absolute_xy_ranges"] = {
        obj: {axis: [round(result["initial_positions"][obj][i] + v, 8)
                     for v in result["position_randomization"]["pose_ranges"][obj][axis]]
              for i, axis in enumerate(("x", "y"))} for obj in OBJECTS
    }
    return result


def read_factors(root):
    info = json.loads((root / "meta/info.json").read_text())
    keys = [k for k in info["features"] if k.startswith(FACTOR_PREFIXES)]
    columns = ["episode_index", "frame_index", "task_index", *keys]
    tables = [pq.read_table(p, columns=columns) for p in sorted((root / "data").rglob("*.parquet"))]
    if not tables:
        raise ValueError("No data Parquet shards")
    table = pa.concat_tables(tables)
    ep = table["episode_index"].to_numpy()
    frame = table["frame_index"].to_numpy()
    if len(set(zip(ep.tolist(), frame.tolist()))) != len(ep):
        raise ValueError("Duplicate (episode_index, frame_index) pairs")
    order = np.lexsort((frame, ep))
    ids, first, counts = np.unique(ep[order], return_index=True, return_counts=True)
    rows = table.take(pa.array(order[first])).to_pylist()
    for r in rows:
        if r["frame_index"] != 0:
            raise ValueError(f"Episode {r['episode_index']} has no initial frame 0")
        for key in keys:
            if r[key] is None or not np.isfinite(r[key]).all():
                raise ValueError(f"Non-finite factor: episode {r['episode_index']}, {key}")
    for episode_id, count in zip(ids, counts):
        observed = np.sort(frame[ep == episode_id])
        if not np.array_equal(observed, np.arange(count)):
            raise ValueError(f"Non-contiguous frames in episode {episode_id}")
    # Validate frame task IDs and ensure the per-episode text stays constant.
    tasks_table = pq.read_table(root / "meta/tasks.parquet").to_pydict()
    texts = tasks_table.get("task", tasks_table.get("__index_level_0__"))
    if texts is None:
        raise ValueError("Unrecognized task metadata schema")
    tasks = dict(zip(tasks_table["task_index"], texts))
    for row in rows:
        values = pc.unique(table["task_index"].filter(pc.equal(table["episode_index"], row["episode_index"]))).to_pylist()
        if len(values) != 1 or values[0] not in tasks:
            raise ValueError("Missing or changing task ID within an episode")
        row["instruction"] = tasks[row["task_index"]]
    if info["total_episodes"] != len(ids) or info["total_frames"] != len(table):
        raise ValueError("Dataset totals do not match metadata")
    metadata_shards = sorted((root / "meta/episodes").rglob("*.parquet"))
    if metadata_shards:
        metadata = pa.concat_tables([pq.read_table(p, columns=["episode_index", "length"]) for p in metadata_shards])
        recorded = {r["episode_index"]: r["length"] for r in metadata.to_pylist()}
        if len(recorded) != len(metadata) or recorded != dict(zip(map(int, ids), map(int, counts))):
            raise ValueError("Episode metadata lengths/IDs do not match recorded frames")
    return info, table, rows, dict(zip(map(int, ids), map(int, counts)))


def make_subset(source, dest, table, ids, info):
    """A separate, factor-only view preserving every selected frame and original IDs."""
    ids = sorted(set(ids))
    available = set(table["episode_index"].to_pylist())
    if not ids or set(ids) - available:
        raise ValueError(f"Empty subset or absent episode IDs: {sorted(set(ids) - available)}")
    if dest.exists():
        # Only remove a directory created by this workflow.
        if not (dest / "verification_view.json").is_file():
            raise ValueError(f"Refusing to replace unmarked directory {dest}")
        shutil.rmtree(dest)
    (dest / "meta").mkdir(parents=True)
    (dest / "data/chunk-000").mkdir(parents=True)
    subset = table.filter(pc.is_in(table["episode_index"], value_set=pa.array(ids, type=pa.int64())))
    pq.write_table(subset, dest / "data/chunk-000/file-000.parquet", compression="zstd")
    view_info = dict(info)
    view_info.update(total_episodes=len(ids), total_frames=len(subset),
                     features={k: v for k, v in info["features"].items() if k in subset.column_names},
                     splits={"verification": ids})
    view_info.pop("video_path", None)
    write_json(dest / "meta/info.json", view_info)
    shutil.copyfile(source / "meta/tasks.parquet", dest / "meta/tasks.parquet")
    write_json(dest / "verification_view.json", {
        "purpose": "factor-only verification view; not a training dataset", "source": str(source),
        "episode_ids": ids, "renumbered": False,
        "preserved": "All selected frames and all position/lighting/color/task factors; no derived frame counts"})
    return subset


def make_specs(dest, config, pose_name="object_pose", include_other_axes=True, bins=(3, 3), minimum=3):
    dest.mkdir(parents=True, exist_ok=True)
    prefix = '@prefix cp: <http://taica.course/cp/ontology#> .\n@prefix spec: <http://taica.course/cp/spec/verification#> .\n\n'
    if len(bins) != 2 or any(type(n) is not int or n < 1 for n in (*bins, minimum)):
        raise ValueError("Grid dimensions and minimum must be positive integers")
    pose = prefix + f'# Configured XY support; {bins[0]} x {bins[1]} cells; >= {minimum} episodes/cell.\n'
    pose += 'spec:object_pose_axis a cp:ObjectPoseAxis .\n'
    for obj in OBJECTS:
        x, y = (config["absolute_xy_ranges"][obj][a] for a in ("x", "y"))
        pose += f'''spec:object_pose_axis cp:hasRequirement spec:{obj}_requirement .
spec:{obj}_requirement a cp:ObjectPositionRequirement ;
    cp:hasTaskObject spec:{obj} ; cp:hasAreaConfiguration spec:{obj}_area ; cp:minEpisodesPerCell {minimum} .
spec:{obj} a cp:TaskObject ; cp:name "{obj}" .
spec:{obj}_area a cp:AreaConfiguration ; cp:hasCoverageGrid spec:{obj}_grid ;
    cp:areaXMin {x[0]} ; cp:areaXMax {x[1]} ; cp:areaYMin {y[0]} ; cp:areaYMax {y[1]} .
spec:{obj}_grid a cp:CoverageGrid ; cp:numCellW {bins[0]} ; cp:numCellH {bins[1]} .
'''
    (dest / f"{pose_name}.ttl").write_text(pose)
    if not include_other_axes:
        return
    light = config["lighting"]
    (dest / "image_augmentation.ttl").write_text(prefix + f'''# Coarse 3 x 3 lighting occupancy screen; >= 3 episodes/cell.
spec:image_augmentation_axis a cp:ImageAugmentationAxis ; cp:hasRequirement spec:rect_light_requirement .
spec:rect_light_requirement a cp:LightingRequirement ; cp:lightName "rect_light" ;
    cp:intensityMin {light['intensity_range'][0]} ; cp:intensityMax {light['intensity_range'][1]} ;
    cp:colorTemperatureMin {light['color_temperature_range'][0]} ; cp:colorTemperatureMax {light['color_temperature_range'][1]} ;
    cp:numBinsIntensity 3 ; cp:numBinsColorTemperature 3 ; cp:minEpisodesPerCell 3 .
''')
    prop = prefix + '# Both official reference forms need >= 20 episodes per object.\n'
    prop += 'spec:object_property_axis a cp:ObjectPropertyAxis .\n'
    for obj in OBJECTS:
        prop += f'''spec:object_property_axis cp:hasRequirement spec:{obj}_reference_requirement .
spec:{obj}_reference_requirement a cp:ColorReferenceRequirement ; cp:hasTaskObject spec:{obj} ;
    cp:hasReference spec:{obj}_by_name, spec:{obj}_by_color ; cp:minEpisodesPerReference 20 .
spec:{obj} a cp:TaskObject ; cp:name "{obj}" .
'''
        for form, cls in (("name", "NameReference"), ("color", "ColorReference")):
            phrase = config["object_references"][obj][form]
            prop += f'spec:{obj}_by_{form} a cp:{cls} ; cp:phrase "{phrase}" .\n'
    (dest / "object_property.ttl").write_text(prop)


def position_grid(xy, ranges, bins=3):
    x, y = ranges["x"], ranges["y"]
    return np.histogram2d(xy[:, 0], xy[:, 1], bins=[np.linspace(*x, bins+1), np.linspace(*y, bins+1)])[0].astype(int)


def summarize(rows, config):
    result = {"episodes": len(rows), "objects": {}, "pairwise_distances_m": {}, "orders": {}, "joint_layouts": {}}
    layouts = np.array([[r[f"object_position.{obj}"][:2] for obj in OBJECTS] for r in rows])
    for index, obj in enumerate(OBJECTS):
        xy = layouts[:, index]
        ranges = config["absolute_xy_ranges"][obj]
        inside = np.all((xy >= [ranges["x"][0], ranges["y"][0]]) & (xy <= [ranges["x"][1], ranges["y"][1]]), axis=1)
        counts = position_grid(xy, ranges)
        center = np.array(config["initial_positions"][obj][:2])
        result["objects"][obj] = {
            "min_xy": xy.min(axis=0).tolist(), "max_xy": xy.max(axis=0).tolist(),
            "mean_xy": xy.mean(axis=0).tolist(), "std_xy": xy.std(axis=0).tolist(),
            "inside_eval_range": int(inside.sum()), "outside_eval_range": int((~inside).sum()),
            "eval_grid_counts_x_y": counts.tolist(), "covered_cells_at_3": int((counts >= 3).sum()),
            "mean_distance_to_eval_center_m": float(np.linalg.norm(xy-center, axis=1).mean()),
            "unique_xy_at_1mm": len(np.unique(np.round(xy / .001), axis=0))}
    for a, b in combinations(range(3), 2):
        distance = np.linalg.norm(layouts[:, a]-layouts[:, b], axis=1)
        delta = layouts[:, b]-layouts[:, a]
        result["pairwise_distances_m"][f"{OBJECTS[a]}--{OBJECTS[b]}"] = {
            "min": float(distance.min()), "median": float(np.median(distance)), "max": float(distance.max()),
            "std": float(distance.std()), "below_8cm": int((distance < .08).sum()),
            "second_right_of_first": int((delta[:, 0] > 0).sum()),
            "second_above_first": int((delta[:, 1] > 0).sum())}
    for i, axis in enumerate(("x", "y")):
        result["orders"][axis] = dict(Counter(" < ".join(OBJECTS[j] for j in np.argsort(layout[:, i], kind="stable")) for layout in layouts))
    for size in (.001, .01, .02):
        _, counts = np.unique(np.round(layouts.reshape(len(rows), -1) / size), axis=0, return_counts=True)
        result["joint_layouts"][f"rounded_{size:g}m"] = {"unique": len(counts), "largest_group": int(counts.max())}
    light = np.array([r["lighting.rect_light"] for r in rows])
    ranges = config["lighting"]
    lc = np.histogram2d(light[:, 0], light[:, 1], bins=[np.linspace(*ranges["intensity_range"], 4), np.linspace(*ranges["color_temperature_range"], 4)])[0].astype(int)
    result["lighting"] = {"min": light.min(axis=0).tolist(), "max": light.max(axis=0).tolist(),
                          "mean": light.mean(axis=0).tolist(), "grid_counts_intensity_temperature": lc.tolist(),
                          "covered_cells_at_3": int((lc >= 3).sum()), "outside_eval_ranges": int(len(rows)-lc.sum())}
    result["instructions"] = dict(Counter(r["instruction"] for r in rows))
    joint_light_form = np.zeros((3, 3, 2), dtype=int)
    for row in rows:
        intensity, temperature = row["lighting.rect_light"]
        i = int((intensity-ranges["intensity_range"][0]) / (ranges["intensity_range"][1]-ranges["intensity_range"][0])*3)
        j = int((temperature-ranges["color_temperature_range"][0]) / (ranges["color_temperature_range"][1]-ranges["color_temperature_range"][0])*3)
        # int() truncates toward zero: checking bin indices would incorrectly
        # admit values just below the minimum or above the maximum.
        if (ranges["intensity_range"][0] <= intensity <= ranges["intensity_range"][1]
                and ranges["color_temperature_range"][0] <= temperature <= ranges["color_temperature_range"][1]):
            for k, form in enumerate(("color", "name")):
                if all(config["object_references"][obj][form] in row["instruction"] for obj in OBJECTS):
                    joint_light_form[min(i,2), min(j,2), k] += 1
    result["lighting_instruction_joint"] = {
        "counts_intensity_temperature_color_then_name": joint_light_form.tolist(),
        "occupied_of_18": int((joint_light_form > 0).sum()), "minimum_count": int(joint_light_form.min()),
        "note": "Supplementary joint strata; no claim that marginal spec passes ensure joint sufficiency"}
    result["colors"] = {obj: {"min": np.min([r[f"object_color.{obj}"] for r in rows], axis=0).tolist(),
                              "max": np.max([r[f"object_color.{obj}"] for r in rows], axis=0).tolist()} for obj in OBJECTS}
    return result


def figures(out, groups, config):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    full, train = groups["full"], groups.get("train", [])
    for ax, obj in zip(axes, OBJECTS):
        xy = np.array([r[f"object_position.{obj}"][:2] for r in full])
        training = np.array([r[f"object_position.{obj}"][:2] for r in train])
        ax.scatter(*xy.T, s=30, facecolors="none", edgecolors="#888", label="Full dataset")
        if len(training):
            ax.scatter(*training.T, s=12, color=COLORS[obj], label="Training")
        x, y = (config["absolute_xy_ranges"][obj][a] for a in ("x", "y"))
        ax.add_patch(Rectangle((x[0], y[0]), x[1]-x[0], y[1]-y[0], fill=False, edgecolor="black", lw=2, label="Official eval support"))
        ax.set(title=obj, xlabel="Initial X (m)", ylabel="Initial Y (m)", aspect="equal")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Recorded first-frame positions versus official evaluation ranges")
    fig.savefig(out / "initial_xy.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for label, rows in groups.items():
        light = np.array([r["lighting.rect_light"] for r in rows])
        axes[0].scatter(*light.T, s=18 if label == "full" else 8, alpha=.6, label=label)
    axes[0].set(xlabel="RectLight intensity", ylabel="Color temperature (K)")
    for v in np.linspace(*config["lighting"]["intensity_range"], 4): axes[0].axvline(v, color="gray", lw=.5)
    for v in np.linspace(*config["lighting"]["color_temperature_range"], 4): axes[0].axhline(v, color="gray", lw=.5)
    axes[0].legend()
    for idx, (label, rows) in enumerate(groups.items()):
        counts = [sum(config["object_references"]["green_block"][form] in r["instruction"] for r in rows) for form in ("name", "color")]
        bars = axes[1].bar(np.arange(2) + idx*.35, counts, .35, label=label)
        axes[1].bar_label(bars)
    axes[1].set(xticks=[.175, 1.175], xticklabels=["Name form", "Color form"], ylabel="Episodes")
    axes[1].legend(loc="upper center", bbox_to_anchor=(.5, 1.15), ncol=2)
    fig.savefig(out / "lighting_instructions.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    layouts = np.array([[r[f"object_position.{o}"][:2] for o in OBJECTS] for r in full])
    for a, b in combinations(range(3), 2):
        axes[0].hist(np.linalg.norm(layouts[:, a]-layouts[:, b], axis=1), bins=12, alpha=.5, label=f"{OBJECTS[a][:3]}–{OBJECTS[b][:3]}")
    axes[0].axvline(.08, color="black", ls="--", label="8 cm configured separation")
    axes[0].set(xlabel="Initial pairwise XY distance (m)", ylabel="Episodes"); axes[0].legend(fontsize=8)
    # Translation-invariant shape, anchored at the blue block; full joint diversity is separate.
    for i, obj in enumerate(OBJECTS):
        delta = layouts[:, i] - layouts[:, 1]
        axes[1].scatter(*delta.T, s=12, color=COLORS[obj], label=obj)
    axes[1].set(xlabel="X relative to blue (m)", ylabel="Y relative to blue (m)", aspect="equal")
    axes[1].legend(fontsize=8)
    fig.savefig(out / "relative_layouts.png", dpi=180); plt.close(fig)


def run_command(args, logfile, allowed=(0,)):
    with Path(logfile).open("w") as log:
        result = subprocess.run([str(a) for a in args], stdout=log, stderr=subprocess.STDOUT)
    if result.returncode not in allowed:
        raise RuntimeError(f"Command failed ({result.returncode}); see {logfile}")
    return result.returncode


def download(repo, revision, root, authenticated=False):
    from huggingface_hub import HfApi, hf_hub_download
    token = None if authenticated else False
    info = HfApi(token=token).dataset_info(repo, revision=revision, files_metadata=True)
    files = []
    for f in info.siblings:
        name = f.rfilename
        if name == "README.md" or (name.startswith("meta/") and name.endswith((".json", ".jsonl", ".parquet"))) or (name.startswith("data/") and name.endswith(".parquet")):
            hf_hub_download(repo, name, repo_type="dataset", revision=info.sha, local_dir=root, token=token)
            files.append(name)
    return info.sha, files


def probe_evaluation(out, authenticated=False, revision=None):
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError
    repo = "pai26-group6/toyblocks-eval-results"
    try:
        info = HfApi(token=None if authenticated else False).dataset_info(repo, revision=revision, files_metadata=True)
    except HfHubHTTPError as exc:
        status = getattr(exc.response, "status_code", None)
        result = {"repo": repo, "accessible": False, "http_status": status,
                  "authentication_used": authenticated,
                  "limitation": "HTTP status alone cannot distinguish a private, missing, or unauthorized repository; no rollout outcomes independently verified."}
        write_json(out / "evaluation_access.json", result)
        return
    result = {"repo": repo, "accessible": True, "revision": info.sha,
              "authentication_used": authenticated, "files": [f.rfilename for f in info.siblings], "downloaded": []}
    for f in info.siblings:
        if f.rfilename.endswith((".jsonl", ".json", ".csv", ".md", ".txt", ".py", ".log")) and (f.size is None or f.size < 10_000_000):
            local = hf_hub_download(repo, f.rfilename, repo_type="dataset", revision=info.sha,
                                    local_dir=Path("datasets/pai26-group6/toyblocks-eval-results"), token=None if authenticated else False)
            result["downloaded"].append({"path": str(local), "sha256": sha256(local)})
    write_json(out / "evaluation_access.json", result)


def resolve_training_ids(repo, explicit_ids=None, full_only=False):
    """Preserve the documented V1 default; never invent a split for later versions."""
    if full_only and explicit_ids is not None:
        raise ValueError("--full-only and explicit training IDs are mutually exclusive")
    if full_only:
        return None
    if explicit_ids is not None:
        if not explicit_ids or any(type(i) is not int for i in explicit_ids) or len(set(explicit_ids)) != len(explicit_ids):
            raise ValueError("Training IDs must be a nonempty list of unique integers")
        return sorted(explicit_ids)
    return list(range(74)) if repo == "pai26-group6/toyblocks-v1" else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="pai26-group6/toyblocks-v1")
    parser.add_argument("--revision", help="Immutable dataset revision; required for offline non-V1 runs")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--training-ids", type=Path, help="JSON array of explicit episode IDs; V1 default is 0..73")
    parser.add_argument("--full-only", action="store_true", help="Verify all episodes without claiming a policy training split")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--probe-eval", action="store_true")
    parser.add_argument("--authenticated", action="store_true", help="Use locally saved HF credentials; never put a token on the command line")
    args = parser.parse_args()
    args.dataset = args.dataset or Path("datasets") / args.repo
    args.output = args.output or Path("reports/data_verification") / args.repo.split("/")[-1].removeprefix("toyblocks-")
    if args.revision is None and args.repo == "pai26-group6/toyblocks-v1":
        args.revision = V1_REVISION
    if args.revision is None and not args.download:
        parser.error("Offline non-V1 verification requires --revision")
    out = args.output; out.mkdir(parents=True, exist_ok=True)
    if args.download:
        args.revision, _ = download(args.repo, args.revision, args.dataset, args.authenticated)
    if args.probe_eval:
        probe_evaluation(out, args.authenticated)
    config = inspect_config(EVAL_CONFIG)
    write_json(out / "configurations.json", {"official_evaluation": config, "current_collection": inspect_config(COLLECTION_CONFIG)})
    info, table, rows, frame_counts = read_factors(args.dataset)
    ids = resolve_training_ids(args.repo, json.loads(args.training_ids.read_text()) if args.training_ids else None, args.full_only)
    subset_path = Path("datasets/verification_views") / f"{args.dataset.name}-train"
    subset = make_subset(args.dataset, subset_path, table, ids, info) if ids is not None else None
    groups = {"full": rows}
    if ids is not None:
        groups["train"] = [r for r in rows if r["episode_index"] in ids]
    summaries = {label: summarize(group, config) for label, group in groups.items()}
    write_json(out / "analysis.json", summaries)
    write_json(out / "training_episode_ids.json", ids)
    facts = []
    for row in rows:
        flat = {"episode_index": row["episode_index"], "training": row["episode_index"] in ids if ids is not None else None,
                "frames": frame_counts[row["episode_index"]], "task_index": row["task_index"], "instruction": row["instruction"]}
        for key, value in row.items():
            if key.startswith(FACTOR_PREFIXES):
                for i, v in enumerate(value): flat[f"{key}.{i}"] = v
        facts.append(flat)
    csv_rows(out / "episode_factors.csv", facts)
    grid_rows = []
    for label, summary in summaries.items():
        for obj, values in summary["objects"].items():
            ranges = config["absolute_xy_ranges"][obj]
            for i in range(3):
                for j in range(3):
                    n = values["eval_grid_counts_x_y"][i][j]
                    grid_rows.append({"subset": label, "object": obj, "i": i, "j": j,
                                      "x_min": ranges["x"][0]+.02*i, "x_max": ranges["x"][0]+.02*(i+1),
                                      "y_min": ranges["y"][0]+.02*j, "y_max": ranges["y"][0]+.02*(j+1),
                                      "episodes": n, "minimum": 3, "deficit": max(0, 3-n)})
    csv_rows(out / "position_cell_deficits.csv", grid_rows)
    figures(out / "figures", groups, config)
    spec_dir = Path("specs/data_verification")
    # Existing official specifications are the fixed audit contract across versions.
    specs = [spec_dir / f"{axis}.ttl" for axis in ("object_pose", "image_augmentation", "object_property")]
    if args.repo == "pai26-group6/toyblocks-v1" and Path("logs/collect100.log").is_file():
        import re
        attempts = re.findall(r"\[Data Usage\](\d+)/100 (success|fail)\.", Path("logs/collect100.log").read_text())
        write_json(out / "collection_log_summary.json", {
            "source": "logs/collect100.log", "sha256": sha256("logs/collect100.log"),
            "attempt_status_lines": len(attempts), "successes": sum(s == "success" for _, s in attempts),
            "failures": sum(s == "fail" for _, s in attempts),
            "limitation": "Historical V1 collection log reports outcomes; no physical success replay. Not evidence about V2/V3 collection."})
    statuses = {}
    sources = [("full", args.dataset)] + ([("train", subset_path)] if ids is not None else [])
    for label, root in sources:
        store_name = f"{args.dataset.name}-{label}"
        store = out / "stores" / store_name
        run_command([sys.executable, "scripts/store.py", "ingest", "--dataset", root, "--stores", out / "stores",
                     "--name", store_name, "--task", "Public-ToyBlocksCollection-v0"], out / f"{label}_ingest.txt")
        code = run_command([sys.executable, "scripts/store.py", "verify", "--store", store, "--spec", *specs,
                            "--format", "text", "--json", out / f"{label}_verification.json"], out / f"{label}_verification.txt", allowed=(0, 1))
        result = json.loads((out / f"{label}_verification.json").read_text())
        if any(check["errors"] for check in result["checks"]):
            raise RuntimeError(f"Verification errors; inspect {label}_verification.json")
        statuses[label] = {"exit_code": code, "coverage_passed": result["passed"]}
        run_command([sys.executable, "scripts/store.py", "query", "--store", store,
                     "--query-file", "queries/uncovered_cells.rq", "--format", "csv"], out / f"{label}_uncovered_cells.csv")
    paths = [p for p in args.dataset.rglob("*") if p.is_file() and ".cache" not in p.parts]
    split_provenance = "Explicit training IDs supplied" if ids is not None else "No actual policy split supplied; full dataset only. HF storage split labels are not evidence of a policy split."
    training_metadata = out / "training_configuration.json"
    if training_metadata.is_file() and ids is not None:
        training_config = json.loads(training_metadata.read_text())
        matching = [f for f in training_config["files"] if f["dataset"]["episodes"] == ids
                    and f["dataset"]["repo_id"] == args.repo]
        if not matching:
            raise ValueError("Published training configuration does not match selected episode IDs/repository")
        split_provenance = "User-supplied IDs corroborated by published tagged training JSON; dataset revision in that JSON is unset; evaluated local checkpoint weights not downloaded or hashed."
    write_json(out / "manifest.json", {
        "generated_utc": datetime.now(timezone.utc).isoformat(), "repo": args.repo, "revision": args.revision,
        "git_commit": subprocess.check_output(["git", "--no-optional-locks", "rev-parse", "HEAD"], text=True).strip(),
        "git_branch": subprocess.check_output(["git", "--no-optional-locks", "branch", "--show-current"], text=True).strip(),
        "working_changes": subprocess.check_output(["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "diff", "--name-only", "--",
            ".gitignore", "scripts/store.py", "tests/test_image_augmentation_and_object_property.py",
            "tests/test_rollout_comparison.py"], text=True).splitlines(),
        "workflow_sha256": sha256(__file__),
        "files": [{"path": str(p.relative_to(args.dataset)), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(paths)],
        "training_ids": ids, "held_out_ids": sorted(set(frame_counts)-set(ids)) if ids is not None else None,
        "split_provenance": split_provenance,
        "episode_count": len(rows), "frames": len(table), "training_frames": len(subset) if subset is not None else None,
        "frame_counts": frame_counts, "official_commands": statuses,
        "dataset_meta_episode_schema": str(pq.read_schema(next((args.dataset / "meta/episodes").rglob("*.parquet"))))
            if (args.dataset / "meta/episodes").exists() else None,
    })
    print(json.dumps({"episodes": len(rows), "training": len(ids) if ids is not None else None, "official": statuses}, indent=2))


if __name__ == "__main__":
    main()
