#!/usr/bin/env python3
"""Compare pinned logs with the training store on official and collection support."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import shutil
import sys

from verify_dataset import (EVAL_CONFIG, OBJECTS, csv_rows, inspect_config, make_specs,
                            read_factors, run_command, sha256, summarize, write_json)
from data_verification.rollout_log import read_rollout_log
import matplotlib.pyplot as plt
import numpy as np


def wilson(successes, total):
    if total == 0:
        return None
    z = 1.959963984540054
    p = successes / total
    d = 1 + z*z/total
    c = (p + z*z/(2*total))/d
    w = z*math.sqrt(p*(1-p)/total + z*z/(4*total*total))/d
    return [max(0., c-w), min(1., c+w)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=Path("datasets/pai26-group6/toyblocks-eval-results"))
    parser.add_argument("--report", type=Path, default=Path("reports/data_verification/v1"))
    parser.add_argument("--store", type=Path, default=Path("reports/data_verification/v1/stores/toyblocks-v1-train"))
    parser.add_argument("--training-dataset", type=Path, default=Path("datasets/verification_views/toyblocks-v1-train"))
    args = parser.parse_args()
    access = json.loads((args.report / "evaluation_access.json").read_text())
    if not access["accessible"]:
        raise SystemExit("Evaluation logs unavailable; authenticate locally and probe again")
    diag_path = args.evaluation / "act_v1/eval_files/diag_train_positions_eval.py"
    diag = inspect_config(diag_path)
    write_json(args.report / "diagnostic_configuration.json", diag)
    spec_dir = Path("specs/data_verification")
    make_specs(spec_dir, diag, pose_name="object_pose_collection_reference", include_other_axes=False)
    out = args.report / "rollouts"; out.mkdir(parents=True, exist_ok=True)
    _, _, training, _ = read_factors(args.training_dataset)
    write_json(args.report / "collection_reference_analysis.json", summarize(training, diag))
    layouts = np.array([[r[f"object_position.{o}"][:2] for o in OBJECTS] for r in training])
    official_hash = sha256(EVAL_CONFIG)
    diagnostic_hash = sha256(diag_path)
    summaries = []
    coverage_rows = []
    logs = sorted(args.evaluation.rglob("*.jsonl"))
    if not logs:
        raise SystemExit("No JSONL rollout logs downloaded")
    for path in logs:
        log = read_rollout_log(path)
        declared_hash = log.header.get("eval_sha256")
        category = "official" if declared_hash == official_hash else "diagnostic" if declared_hash == diagnostic_hash else "unverified_configuration"
        text_path = path.with_name("run.log")
        horizon_match = re.search(r"chunk_size=(\d+), n_action_steps=(\d+)", text_path.read_text()) if text_path.is_file() else None
        entry = {
            "name": path.parent.name, "log": str(path), "log_sha256": sha256(path),
            "evaluation_repo_revision": access["revision"], "category": category,
            "eval_file": log.header.get("eval_file"), "eval_sha256": declared_hash,
            "configuration_hash_verified": category != "unverified_configuration",
            "horizon": int(horizon_match[2]) if horizon_match else None,
            "seed": log.header.get("seed"), "finished": log.finished, "successes": log.successes,
            "failures": log.finished-log.successes, "aborted": log.aborted,
            "success_rate_finished": log.successes/log.finished if log.finished else None,
            "success_rate_95pct_wilson": wilson(log.successes, log.finished),
            "coverage": {}, "nearest_training_layout": [],
        }
        # Both screens are reported explicitly: official support answers the required
        # V1 audit; collection support answers whether diagnostic starts resemble training.
        for reference, pose in (("official_support", "object_pose"), ("collection_support", "object_pose_collection_reference")):
            spec_paths = [spec_dir / f"{p}.ttl" for p in (pose, "image_augmentation", "object_property")]
            result_path = out / f"{log.name}_{reference}.json"
            run_command([sys.executable, "scripts/store.py", "compare", "--store", args.store, "--spec", *spec_paths,
                         "--rollout-log", path, "--format", "text", "--json", result_path],
                        out / f"{log.name}_{reference}.txt")
            result = json.loads(result_path.read_text())
            shutil.copytree(args.store / "figures/compare", out / "figures" / f"{log.name}_{reference}", dirs_exist_ok=True)
            if result["checks"] or any(c["errors"] for c in result["comparisons"]):
                raise RuntimeError(f"Incomplete rollout comparison: {result_path}")
            combined = result["combined"][0]
            inside, success_in = combined["runs_in_distribution"], combined["successes_in_distribution"]
            entry["coverage"][reference] = {
                "inside": inside, "successes_inside": success_in,
                "outside": log.finished-inside, "successes_outside": log.successes-success_in,
                "inside_95pct_wilson": wilson(success_in, inside),
                "outside_95pct_wilson": wilson(log.successes-success_in, log.finished-inside),
                "axes": {c["spec"]: {"inside": c["runs_in_distribution"], "successes_inside": c["successes_in_distribution"]} for c in result["comparisons"]}}
            coverage_rows.append({"run": entry["name"], "category": category, "horizon": entry["horizon"],
                                  "reference": reference, "finished": log.finished, "successes": log.successes,
                                  "aborted": log.aborted, "inside": inside, "successes_inside": success_in,
                                  "outside": log.finished-inside, "successes_outside": log.successes-success_in})
        for run in log.runs:
            xy = np.array([run.object_positions[o][:2] for o in OBJECTS])
            distances = np.linalg.norm(layouts - xy, axis=2)
            # One actual training layout must be close for all blocks simultaneously.
            nearest = np.argmin(distances.max(axis=1))
            entry["nearest_training_layout"].append({
                "episode": run.index, "status": run.status, "training_episode": training[nearest]["episode_index"],
                "max_block_xy_distance_m": float(distances[nearest].max()),
                "rms_block_xy_distance_m": float(np.sqrt(np.mean(distances[nearest]**2))),
            })
        summaries.append(entry)
    write_json(out / "summary.json", summaries)
    csv_rows(out / "success_by_coverage.csv", coverage_rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for i, entry in enumerate(summaries):
        p = entry["success_rate_finished"]
        low, high = entry["success_rate_95pct_wilson"]
        axes[0].bar(i, p, color="#922b21" if entry["category"] == "official" else "#2874a6")
        axes[0].errorbar(i, p, yerr=[[max(0.,p-low)], [max(0.,high-p)]], color="black", capsize=4)
        axes[0].text(i, high+.03, f"{entry['successes']}/{entry['finished']}\n{entry['aborted']} aborted", ha="center", fontsize=8)
        distances = [v["max_block_xy_distance_m"] for v in entry["nearest_training_layout"] if v["status"] != "aborted"]
        axes[1].scatter(np.full(len(distances), i), distances, alpha=.6)
    labels = [s["name"].replace("_", "\n", 1) for s in summaries]
    for ax in axes:
        ax.set_xticks(range(len(labels)), labels, fontsize=8)
    axes[0].set(ylabel="Success rate of finished episodes", ylim=(0, 1.15), title="Separate runs; 95% Wilson intervals")
    axes[1].set(ylabel="Closest training layout: max block XY gap (m)", title="Joint layout proximity; finished runs only")
    fig.savefig(args.report / "figures/rollout_comparison.png", dpi=180); plt.close(fig)
    print(json.dumps([{k: e[k] for k in ("name", "category", "finished", "successes", "aborted", "coverage")} for e in summaries], indent=2))


if __name__ == "__main__":
    main()
