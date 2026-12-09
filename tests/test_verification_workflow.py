"""Regression checks for CPU verification views and distribution summaries."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

spec = importlib.util.spec_from_file_location(
    "verification_workflow", Path(__file__).parents[1] / "scripts/verification/verify_dataset.py"
)
workflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "source"
    (root / "meta").mkdir(parents=True)
    (root / "data").mkdir()
    rows = []
    # Deliberately nonconsecutive episode IDs and shuffled frames across shards.
    for episode, n in ((2, 3), (8, 2)):
        for frame in range(n):
            rows.append({"episode_index": episode, "frame_index": frame, "task_index": episode % 2,
                         "object_position.green_block": [float(episode), float(frame), .4]})
    table = pa.Table.from_pylist(rows)
    pq.write_table(table.take(pa.array([3, 1, 0])), root / "data/a.parquet")
    pq.write_table(table.take(pa.array([4, 2])), root / "data/b.parquet")
    info = {"total_episodes": 2, "total_frames": 5, "features": {
        "object_position.green_block": {"dtype": "float32", "shape": [3]},
        "episode_index": {}, "frame_index": {}, "task_index": {}}}
    (root / "meta/info.json").write_text(json.dumps(info))
    pq.write_table(pa.table({"task_index": [0], "task": ["pick up bridge"]}), root / "meta/tasks.parquet")
    return root


def test_first_frames_and_subset_preserve_ids_and_counts(dataset, tmp_path):
    from data_verification.dataset import read_initial_placements
    before = {str(p): workflow.sha256(p) for p in dataset.rglob("*") if p.is_file()}
    info, table, rows, counts = workflow.read_factors(dataset)
    assert [r["episode_index"] for r in rows] == [2, 8]
    assert [r["frame_index"] for r in rows] == [0, 0]
    assert counts == {2: 3, 8: 2}
    dest = tmp_path / "view"
    workflow.make_subset(dataset, dest, table, [8], info)
    official = read_initial_placements(dest)
    assert official.episode_indices == [8]
    assert official.frame_counts == {8: 2}
    assert official.placements[0].x == 8
    assert before == {str(p): workflow.sha256(p) for p in dataset.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="absent episode"):
        workflow.make_subset(dataset, tmp_path / "missing", table, [7], info)


def test_subset_does_not_replace_unmarked_directory(dataset, tmp_path):
    info, table, _, _ = workflow.read_factors(dataset)
    dest = tmp_path / "teammate_work"
    dest.mkdir()
    (dest / "keep").write_text("existing work")
    with pytest.raises(ValueError, match="Refusing"):
        workflow.make_subset(dataset, dest, table, [2], info)
    assert (dest / "keep").read_text() == "existing work"


def test_duplicate_frames_are_rejected(dataset):
    pq.write_table(pq.read_table(dataset / "data/a.parquet"), dataset / "data/duplicate.parquet")
    with pytest.raises(ValueError, match="Duplicate"):
        workflow.read_factors(dataset)


def test_missing_frame_zero_is_rejected(dataset):
    t = pq.read_table(dataset / "data/a.parquet")
    pq.write_table(t.filter(pa.array([True, True, False])), dataset / "data/a.parquet")
    with pytest.raises(ValueError, match="initial frame 0"):
        workflow.read_factors(dataset)


def test_episode_metadata_lengths_must_match_frames(dataset):
    folder = dataset / "meta/episodes/chunk-000"
    folder.mkdir(parents=True)
    path = folder / "file-000.parquet"
    pq.write_table(pa.table({"episode_index": [2, 8], "length": [3, 2]}), path)
    assert workflow.read_factors(dataset)[3] == {2: 3, 8: 2}
    pq.write_table(pa.table({"episode_index": [2, 8], "length": [4, 2]}), path)
    with pytest.raises(ValueError, match="metadata lengths/IDs"):
        workflow.read_factors(dataset)


def test_grid_includes_upper_boundary_and_excludes_outside():
    counts = workflow.position_grid(np.array([[0, 0], [1, 1], [.5, .5], [1.01, .5], [-.01, .5]]),
                                    {"x": [0, 1], "y": [0, 1]})
    assert counts.sum() == 3
    assert counts[0, 0] == 1
    assert counts[2, 2] == 1


@pytest.mark.parametrize("lighting,expected", [
    ([2499.99, 4000.0], 0), ([8000.01, 4000.0], 0),
    ([4000.0, 2999.99], 0), ([4000.0, 6500.01], 0),
    ([2500.0, 3000.0], 1), ([8000.0, 6500.0], 1),
])
def test_joint_lighting_counts_exclude_outside_and_include_endpoints(lighting, expected):
    config = workflow.inspect_config(workflow.EVAL_CONFIG)
    row = {"lighting.rect_light": lighting,
           "instruction": "pick up the bridge, the cylinder and the triangle and place them into the storage box."}
    for obj in workflow.OBJECTS:
        row[f"object_position.{obj}"] = config["initial_positions"][obj]
        row[f"object_color.{obj}"] = [0.2, 0.2, 0.2]
    result = workflow.summarize([row], config)["lighting_instruction_joint"]
    assert np.asarray(result["counts_intensity_temperature_color_then_name"]).sum() == expected


def test_official_ranges_are_offsets_from_eval_bases():
    config = workflow.inspect_config(workflow.EVAL_CONFIG)
    assert config["absolute_xy_ranges"]["green_block"] == {"x": [3.42, 3.48], "y": [.79, .85]}
    assert config["absolute_xy_ranges"]["blue_block"] == {"x": [3.3, 3.36], "y": [.79, .85]}
    assert config["absolute_xy_ranges"]["red_block"] == {"x": [3.36, 3.42], "y": [.69, .75]}
    assert config["position_randomization"]["min_distance"] == .08


def test_official_cli_json_preserves_decimal_bounds_as_numbers(tmp_path):
    from decimal import Decimal
    from types import SimpleNamespace
    store_spec = importlib.util.spec_from_file_location("store_cli", Path(__file__).parents[1] / "scripts/store.py")
    cli = importlib.util.module_from_spec(store_spec)
    store_spec.loader.exec_module(cli)
    target = tmp_path / "report.json"
    cli._write_json(SimpleNamespace(json=target), SimpleNamespace(to_dict=lambda: {
        "bounds": [Decimal("3.42"), Decimal("3.48")], "cells": {(-1, 2): {"count": 3}}}))
    assert json.loads(target.read_text()) == {"bounds": [3.42, 3.48], "cells": {"[-1,2]": {"count": 3}}}
    with pytest.raises(TypeError):
        cli._json_default(object())
