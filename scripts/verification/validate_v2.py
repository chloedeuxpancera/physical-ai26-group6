#!/usr/bin/env python3
"""Validate the aggregate V2 report against pinned local inputs and independent counts."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image
from rdflib import Graph

from verify_dataset import sha256, write_json
from verify_v2 import PUBLIC_SPECS


def validate(report, source):
    manifest = json.loads((report / "manifest.json").read_text())
    metrics = json.loads((report / "metrics.json").read_text())
    integrity = json.loads((report / "integrity.json").read_text())
    assert integrity["passed"] and integrity["audit_complete"]
    assert integrity["numeric_trajectory_duplicate_check_complete"]
    assert integrity["global_rows_ordered"] and integrity["episode_metadata_verified"]
    assert integrity["episodes"] == metrics["v2"]["official"]["episodes"]
    for item in manifest["input_files"]:
        path = source / item["path"]
        assert path.stat().st_size == item["bytes"] and sha256(path) == item["sha256"], item["path"]
        if item.get("hub_lfs_sha256"):
            assert item["sha256"] == item["hub_lfs_sha256"]
    for path, digest in {**manifest["official_specs_sha256"], **manifest["workflow_sha256"]}.items():
        assert sha256(path) == digest, path
    assert set(manifest["official_specs_sha256"]) == {str(p) for p in PUBLIC_SPECS}
    assert sha256("reports/data_verification/v1/episode_factors.csv") == manifest["baseline_factor_sha256"]
    for result_path in report.glob("*_verification.json"):
        result = json.loads(result_path.read_text())
        label = "v2_train" if result_path.stem.endswith("-train_verification") else "v2"
        data = metrics[label]
        checks = {c["spec"]: c for c in result["checks"]}
        assert all(not c["errors"] and c["num_episodes"] == data["official"]["episodes"] for c in checks.values())
        for spec in ("object_pose", "object_pose_wide"):
            deficient = 0
            for coverage in checks[spec]["axes"][0]["coverage"]:
                obj = coverage["object_name"]
                expected = np.array(data["extra"]["wide"][obj]["counts_x_y"] if spec.endswith("wide")
                                    else data["official"]["objects"][obj]["eval_grid_counts_x_y"])
                assert np.array_equal(np.array(coverage["counts"]), expected.T)
                deficient += int((expected < 3).sum())
            assert checks[spec]["violations"] == deficient
        lighting = checks["image_augmentation"]["axes"][0]["coverage"][0]
        assert np.array_equal(np.array(lighting["counts"]), np.array(data["official"]["lighting"]["grid_counts_intensity_temperature"]).T)
        assert checks["image_augmentation"]["passed"] and checks["object_property"]["passed"]
    parsed = {"json": 0, "png": 0, "ttl": 0}
    files = [p for p in report.rglob("*") if p.is_file()]
    for path in files:
        assert path.suffix in {".json", ".png", ".ttl", ".csv", ".md", ".txt"}, path
        assert path.stat().st_size < 1_000_000, path
        if path.suffix == ".json":
            json.loads(path.read_text(), parse_constant=lambda v: (_ for _ in ()).throw(ValueError(v)))
            parsed["json"] += 1
        elif path.suffix == ".ttl":
            Graph().parse(path, format="turtle"); parsed["ttl"] += 1
        elif path.suffix == ".png":
            with Image.open(path) as img: img.verify()
            parsed["png"] += 1
        if path.suffix != ".png":
            assert not re.search(r"hf_[A-Za-z0-9]{20,}|Bearer\s+[A-Za-z0-9_-]{20,}|-----BEGIN .*PRIVATE KEY", path.read_text()), path
    assert parsed["png"] == 6
    git = ["git", "--no-optional-locks", "-c", "core.fsmonitor=false"]
    subprocess.run([*git, "diff", "--check"], check=True)
    protected = ["reports/data_verification/v1", "reports/data_verification/v2_proposal", "specs/data_verification",
                 "eval", "packages/simulator", "packages/data_generation", "packages/data_verification",
                 "pyproject.toml", "uv.lock", "scripts/verification/requirements.lock"]
    subprocess.run([*git, "diff", "HEAD", "--exit-code", "--", *protected], check=True)
    result = {"status": "passed", "artifacts_parsed": parsed,
              "report_bytes_excluding_validation": sum(p.stat().st_size for p in files if p != report / "validation.json"),
              "checks": ["Pinned input sizes and SHA-256/LFS hashes match", "Full-frame numeric integrity audit passes",
                         "Official verifier and independent position/lighting counts agree",
                         "Published V1 artifacts, original specs, package/simulator/evaluation sources and dependency locks unchanged",
                         "Six compact PNGs and all JSON/Turtle parse", "No raw data, videos, environments or token patterns in report", "Git whitespace check passes"],
              "limitations": "Numeric/metadata verification only; no simulator, video, rotation or policy-performance validation"}
    write_json(report / "validation.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/data_verification/v2"))
    parser.add_argument("--dataset", type=Path, default=Path("datasets/pai26-group6/toyblocks-v2"))
    args = parser.parse_args()
    print(json.dumps(validate(args.output, args.dataset), indent=2))
