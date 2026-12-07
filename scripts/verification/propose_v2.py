#!/usr/bin/env python3
"""Propose initial XY layouts using point separation only; requires GPU validation."""
from pathlib import Path
from itertools import combinations
import numpy as np
from verify_dataset import EVAL_CONFIG, OBJECTS, csv_rows, inspect_config, write_json


def main():
    config = inspect_config(EVAL_CONFIG)
    rng = np.random.default_rng(42)
    ranges = config["absolute_xy_ranges"]
    low = np.array([[ranges[o][a][0] for a in ("x", "y")] for o in OBJECTS])
    high = np.array([[ranges[o][a][1] for a in ("x", "y")] for o in OBJECTS])
    candidates = rng.uniform(low, high, (20000, 3, 2))
    keep = np.ones(len(candidates), dtype=bool)
    for a, b in combinations(range(3), 2):
        keep &= np.linalg.norm(candidates[:, a]-candidates[:, b], axis=1) >= .08
    candidates = candidates[keep]
    cells = np.minimum(((candidates-low)/(high-low)*3).astype(int), 2)
    cell_ids = cells[:, :, 0] + 3*cells[:, :, 1]
    counts = np.zeros((3, 9), dtype=int)
    chosen = []
    available = np.ones(len(candidates), dtype=bool)
    for _ in range(180):
        occupancy = counts[np.arange(3)[None, :], cell_ids]
        score = np.maximum(15-occupancy, 0).sum(axis=1)*100 - occupancy.sum(axis=1)
        score[~available] = -10**9
        index = int(score.argmax())
        chosen.append(index); available[index] = False
        counts[np.arange(3), cell_ids[index]] += 1
    if counts.min() < 15:
        raise RuntimeError("Could not meet proposed quotas; do not relax them silently")
    # A random 30-layout holdout can leave a marginal cell empty. Stratify the
    # held-out proposals too, without reusing any training proposal.
    validation = []
    validation_counts = np.zeros((3, 9), dtype=int)
    for _ in range(30):
        occupancy = validation_counts[np.arange(3)[None, :], cell_ids]
        score = np.maximum(3-occupancy, 0).sum(axis=1)*100 - occupancy.sum(axis=1)
        score[~available] = -10**9
        index = int(score.argmax())
        validation.append(index); available[index] = False
        validation_counts[np.arange(3), cell_ids[index]] += 1
    if validation_counts.min() < 3:
        raise RuntimeError("Could not meet held-out proposal quotas")
    rows = []
    for split, indices in (("train_proposal", chosen), ("validation_proposal", validation)):
        for i, index in enumerate(indices):
            row = {"split": split, "proposal_index": i, "requires_simulator_validation": True}
            for j, obj in enumerate(OBJECTS):
                row[f"{obj}.x"] = float(candidates[index, j, 0])
                row[f"{obj}.y"] = float(candidates[index, j, 1])
            rows.append(row)
    out = Path("reports/data_verification/v2_proposal"); out.mkdir(parents=True, exist_ok=True)
    csv_rows(out / "candidate_initial_xy.csv", rows)
    write_json(out / "collection_recommendation.json", {
        "status": "PROPOSAL ONLY: point-separated XY layouts; GPU simulation and collision/reachability validation required",
        "seed": 42, "candidate_draws": 20000, "point_separated_candidates": len(candidates),
        "training_demonstration_target": 180, "validation_demonstration_target": 30,
        "minimum_successful_training_demos_per_marginal_2cm_cell": 15,
        "budget_rationale": {
            "training": "9 marginal cells per block x 20 planned placements = 180 joint demonstrations; each demonstration contributes to all three blocks. Not a learned sample-complexity bound.",
            "validation": "9 marginal cells x 3 held-out placements = 27; 30 allows 3-4 per cell and is 14.3% of 210 total. A practical loss/coverage check, not 30 policy evaluation rollouts or a powered success-rate benchmark.",
            "limited_time_alternative": {
                "training_demonstrations": 60, "validation_demonstrations": 15,
                "training_target_per_marginal_cell": "6-7", "training_minimum_per_marginal_cell": 5,
                "status": "Budget recommendation only; not included in candidate_initial_xy.csv. Needs joint stratification and simulator validation. The official >=3 screen stays unchanged.",
            },
        },
        "proposed_train_cell_counts_x_plus_3y": {o: counts[j].tolist() for j, o in enumerate(OBJECTS)},
        "proposed_validation_cell_counts_x_plus_3y": {o: validation_counts[j].tolist() for j, o in enumerate(OBJECTS)},
        "initial_positions": {o: config["initial_positions"][o] for o in OBJECTS},
        "pose_ranges": config["position_randomization"]["pose_ranges"],
        "absolute_xy_ranges": ranges, "min_distance": .08,
        "lighting_intensity_range": [2500, 8000], "lighting_temperature_range_K": [3000, 6500],
        "reference_weights": {"name": .5, "color": .5},
        "collection_strategy": "Fill training marginal deficits jointly; replace failed/rejected candidates and recompute observed coverage. Do not count planned layouts as recorded demonstrations.",
        "validation_strategy": "Separate candidate layouts and recorded episodes; never train on held-out trajectories. Use a separate unseen evaluation seed for teammate-run policy assessment.",
        "primary_experiment": "Match official positional support while holding lighting, reference forms and scripted behavior stable. The quotas intentionally stratify the empirical sample; they are not an IID uniform sample.",
        "later_extension": "After validating primary support, add a separately tagged exploratory collection component spanning collection and official layouts. For a 3:1 primary/exploratory budget, add about 60 training successes to the 180 primary successes. Validate the reachable workspace before defining wider numeric bounds; cover feasible intermediate layouts and alternate object orderings.",
        "gpu_validation": ["Robot reachability and complete collision geometry, including storage box/table edges",
                           "Initial settling and camera visibility at every cell and boundary",
                           "8 cm root separation is only the official point proxy, not a collision guarantee",
                           "Successful complete scripted demonstrations in the new blue-red-green X ordering",
                           "Compare recorded first-frame positions against proposed positions after reset/settling"],
    })
    print(f"Proposed 180 train + 30 validation layouts; lowest training cell quota {counts.min()}; not simulator validated")


if __name__ == "__main__":
    main()
