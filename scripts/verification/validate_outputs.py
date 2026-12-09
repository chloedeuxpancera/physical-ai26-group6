#!/usr/bin/env python3
"""Check saved V1 findings, figures, source hashes and the unvalidated V2 proposal."""
import csv
from itertools import combinations
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
from rdflib import Graph
from verify_dataset import OBJECTS, sha256, write_json


def main():
    report = Path("reports/data_verification/v1")
    manifest = json.loads((report / "manifest.json").read_text())
    analysis = json.loads((report / "analysis.json").read_text())
    source = Path("datasets/pai26-group6/toyblocks-v1")
    for file in manifest["files"]:
        assert sha256(source / file["path"]) == file["sha256"], file["path"]
    assert manifest["git_branch"] == "chloe/data-verification"
    # V1 is an immutable historical report; reusable scripts may evolve for V2.
    import hashlib
    published_ref = "95e5c66216ee2e19b7f0586f62e4209c05288881"
    published_script = subprocess.check_output(["git", "show", f"{published_ref}:scripts/verification/verify_dataset.py"])
    assert manifest["workflow_sha256"] == hashlib.sha256(published_script).hexdigest()
    assert not list(source.rglob("*.mp4"))
    for label in ("full", "train"):
        result = json.loads((report / f"{label}_verification.json").read_text())
        assert all(not check["errors"] for check in result["checks"])
        assert all(check["num_episodes"] == analysis[label]["episodes"] for check in result["checks"])
        by_spec = {c["spec"]: c for c in result["checks"]}
        for obj in by_spec["object_pose"]["axes"][0]["coverage"]:
            expected = analysis[label]["objects"][obj["object_name"]]["eval_grid_counts_x_y"]
            assert np.array_equal(np.asarray(obj["counts"]), np.asarray(expected).T)
        light = by_spec["image_augmentation"]["axes"][0]["coverage"][0]
        assert np.array_equal(np.asarray(light["counts"]), np.asarray(analysis[label]["lighting"]["grid_counts_intensity_temperature"]).T)
    rollouts = json.loads((report / "rollouts/summary.json").read_text())
    assert len(rollouts) == 3
    assert all(r["configuration_hash_verified"] for r in rollouts)
    assert sum(r["finished"] for r in rollouts) == 19
    assert sum(r["aborted"] for r in rollouts) == 1
    proposal = Path("reports/data_verification/v2_proposal")
    rows = list(csv.DictReader((proposal / "candidate_initial_xy.csv").open()))
    train = [r for r in rows if r["split"] == "train_proposal"]
    validation = [r for r in rows if r["split"] == "validation_proposal"]
    assert len(train) == 180 and len(validation) == 30
    settings = json.loads((proposal / "collection_recommendation.json").read_text())
    layouts = np.array([[[float(r[f"{o}.x"]), float(r[f"{o}.y"])] for o in OBJECTS] for r in rows])
    assert len(np.unique(layouts.reshape(len(rows), -1), axis=0)) == len(rows)
    for a, b in combinations(range(3), 2):
        assert np.all(np.linalg.norm(layouts[:, a]-layouts[:, b], axis=1) >= .08)
    for j, obj in enumerate(OBJECTS):
        ranges = settings["absolute_xy_ranges"][obj]
        assert np.all(layouts[:, j] >= [ranges["x"][0], ranges["y"][0]])
        assert np.all(layouts[:, j] <= [ranges["x"][1], ranges["y"][1]])
        counts = np.histogram2d(layouts[:180, j, 0], layouts[:180, j, 1],
                                bins=[np.linspace(*ranges["x"], 4), np.linspace(*ranges["y"], 4)])[0]
        assert np.all(counts == 20)
        validation_counts = np.histogram2d(layouts[180:, j, 0], layouts[180:, j, 1],
                                bins=[np.linspace(*ranges["x"], 4), np.linspace(*ranges["y"], 4)])[0]
        assert np.all(validation_counts >= 3)
    parsed = {"json": 0, "turtle": 0, "png": 0}
    for path in [*report.rglob("*"), *proposal.rglob("*")]:
        if path.suffix == ".json":
            json.loads(path.read_text()); parsed["json"] += 1
        elif path.suffix == ".ttl":
            Graph().parse(path, format="turtle"); parsed["turtle"] += 1
        elif path.suffix == ".png":
            with Image.open(path) as picture:
                picture.verify()
            parsed["png"] += 1
    git = ["git", "--no-optional-locks", "-c", "core.fsmonitor=false"]
    subprocess.run([*git, "diff", "--check", "--", ".gitignore", "scripts/store.py",
                    "tests/test_image_augmentation_and_object_property.py", "tests/test_rollout_comparison.py"], check=True)
    # Protect the unchanged official evaluator and simulator/training sources.
    protected = subprocess.check_output([*git, "ls-files", "--", "eval/*.py", "packages/simulator/**/*.py", "pyproject.toml", "uv.lock"], text=True).splitlines()
    subprocess.run([*git, "diff", "--exit-code", "--", *protected], check=True)
    write_json(report / "validation.json", {
        "status": "passed", "artifacts_parsed": parsed,
        "workflow_file_sha256": {str(p): sha256(p) for p in [
            *sorted(Path("scripts/verification").glob("*.py")), Path("scripts/verification/bootstrap.sh"),
            Path("scripts/verification/requirements.lock"), Path("scripts/store.py"),
            Path("tests/test_verification_workflow.py"), Path("tests/test_image_augmentation_and_object_property.py"),
            Path("tests/test_rollout_comparison.py"),
            *sorted(Path("specs/data_verification").glob("*.ttl"))]},
        "checks": ["Canonical input SHA-256 unchanged", "Official and independent position/lighting counts agree",
                   "Both subset checks have zero execution/spec errors", "Rollout config hashes match; 19 finished, one aborted",
                   "Proposal: 180 train + 30 validation, unique, in range, point separated; every train cell has 20 placements; every validation cell has at least 3",
                   "All saved JSON/Turtle/PNG files parse", "Git whitespace check passes", "Simulator, official eval and training configuration unchanged"],
        "gpu_validation": "not performed; proposal remains unvalidated in simulator"})
    print(json.dumps({"validation": "passed", **parsed}, indent=2))


if __name__ == "__main__":
    main()
