"""V2 integrity, unchanged screens, and full-dataset mode regressions."""
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/verification"))
from dataset_integrity import audit_dataset
from verify_dataset import resolve_training_ids, make_specs, inspect_config, EVAL_CONFIG
from verify_v2 import wide_statistics, order_counts, reported_stages


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "dataset"
    (root / "data").mkdir(parents=True)
    (root / "meta/episodes").mkdir(parents=True)
    arrays = {
        "episode_index": pa.array([0, 0, 1, 1], type=pa.int64()),
        "frame_index": pa.array([0, 1, 0, 1], type=pa.int64()),
        "index": pa.array([0, 1, 2, 3], type=pa.int64()),
        "task_index": pa.array([0]*4, type=pa.int64()),
        "timestamp": pa.array([0, .1, 0, .1], type=pa.float32()),
        "action": pa.array([[0, 1], [1, 2], [2, 3], [3, 4]], type=pa.list_(pa.float32())),
        "object_position.green_block": pa.array([[3.2, .7, .4], [3.2, .7, .4], [3.4, .8, .4], [3.4, .8, .4]], type=pa.list_(pa.float32())),
    }
    table = pa.table(arrays)
    widths = {"action": 2, "object_position.green_block": 3}
    features = {key: {"dtype": "float32" if pa.types.is_floating(arr.type) or key in widths else "int64",
                      "shape": [widths.get(key, 1)]} for key, arr in arrays.items()}
    (root / "meta/info.json").write_text(json.dumps({"total_episodes": 2, "total_frames": 4, "fps": 10,
                                                    "splits": {"train": "0:2"}, "features": features}))
    pq.write_table(pa.table({"task_index": [0], "task": ["pick up bridge"]}), root / "meta/tasks.parquet")
    pq.write_table(pa.table({"episode_index": [0, 1], "length": [2, 2], "dataset_from_index": [0, 2],
                            "dataset_to_index": [2, 4], "tasks": [["pick up bridge"], ["pick up bridge"]]}), root / "meta/episodes/a.parquet")
    save(root, table)
    return root, table


def save(root, table):
    # Episode 0 crosses a shard boundary, exercising streaming digest stability.
    pq.write_table(table.slice(0, 1), root / "data/a.parquet")
    pq.write_table(table.slice(1), root / "data/b.parquet")


def change(table, key, values, dtype=None):
    index = table.schema.get_field_index(key)
    return table.set_column(index, key, pa.array(values, type=dtype or table.schema.field(index).type))


def test_clean_streamed_dataset_and_no_invented_split(dataset):
    root, _ = dataset
    r = audit_dataset(root, batch_size=1)
    assert r["passed"] and r["audit_complete"]
    assert (r["frames"], r["episodes"]) == (4, 2)
    assert r["global_rows_ordered"] and r["episode_metadata_verified"]
    assert r["orientation_fields"] == []
    assert resolve_training_ids("pai26-group6/toyblocks-v2") is None
    assert resolve_training_ids("pai26-group6/toyblocks-v3") is None
    assert resolve_training_ids("pai26-group6/toyblocks-v1") == list(range(74))
    assert resolve_training_ids("pai26-group6/toyblocks-v1", full_only=True) is None


@pytest.mark.parametrize("batch_size", [1, 3, 100])
def test_duplicate_payloads_detected_across_shards_and_batch_sizes(dataset, batch_size):
    root, table = dataset
    for key in ("action", "object_position.green_block"):
        values = table[key].to_pylist()
        table = change(table, key, values[:2]*2)
    save(root, table)
    r = audit_dataset(root, batch_size=batch_size)
    assert not r["passed"]
    assert r["numeric_trajectory_duplicate_check_complete"]
    assert r["duplicate_numeric_trajectory_groups"] == [[0, 1]]


@pytest.mark.parametrize("key,value", [("action", [float("nan"), 1]), ("action", None),
                                      ("object_position.green_block", [None, .8, .4])])
def test_missing_and_nonfinite_noninitial_frames_rejected(dataset, key, value):
    root, table = dataset
    values = table[key].to_pylist(); values[-1] = value
    save(root, change(table, key, values))
    r = audit_dataset(root)
    assert not r["passed"]
    assert not r["numeric_trajectory_duplicate_check_complete"]


@pytest.mark.parametrize("key,values,expected", [
    ("frame_index", [0, 1, 0, 0], "duplicate_episode_frame_keys"),
    ("index", [0, 1, 2, 2], "duplicate_global_indices"),
    ("timestamp", [0, .1, 0, .2], "timestamp_mismatches"),
    ("task_index", [0, 0, 0, 3], "unknown_task_rows"),
])
def test_frame_and_task_integrity_failures(dataset, key, values, expected):
    root, table = dataset
    save(root, change(table, key, values))
    r = audit_dataset(root)
    assert not r["passed"] and r[expected] == 1


def test_metadata_lengths_rejected(dataset):
    root, _ = dataset
    p = root / "meta/episodes/a.parquet"
    t = pq.read_table(p); pq.write_table(change(t, "length", [2, 3]), p)
    r = audit_dataset(root)
    assert not r["passed"] and any("metadata length" in e for e in r["errors"])


def test_wrong_vector_width_and_dtype_rejected(dataset):
    root, table = dataset
    save(root, change(table, "object_position.green_block", [[3.2, .7]]*4))
    r = audit_dataset(root)
    assert not r["passed"] and r["columns"]["object_position.green_block"]["wrong_width_rows"] == 4
    save(root, change(table, "action", table["action"].to_pylist(), pa.list_(pa.float64())))
    r = audit_dataset(root)
    assert not r["passed"] and any("dtype" in e for e in r["errors"])


def test_nonfinite_scalar_key_reports_incomplete_audit(dataset):
    root, table = dataset
    save(root, change(table, "timestamp", [0, .1, 0, float("nan")]))
    r = audit_dataset(root)
    assert not r["passed"] and not r["audit_complete"]


@pytest.mark.parametrize("ids", [[], [0, 0], [True], [1.5]])
def test_invalid_explicit_split(ids):
    with pytest.raises(ValueError): resolve_training_ids("pai26-group6/toyblocks-v2", ids)


def test_explicit_split_and_full_mode():
    assert resolve_training_ids("pai26-group6/toyblocks-v2", [8, 2]) == [2, 8]
    with pytest.raises(ValueError): resolve_training_ids("pai26-group6/toyblocks-v2", [0], True)


def test_wide_grid_boundaries_outliers_and_tolerance():
    r = wide_statistics([[3.20, .68], [3.55, 1.0], [3.551, .8], [3.20-5e-7, .8]])
    assert (r["inside"], r["outside"], r["outside_beyond_1um"]) == (2, 2, 1)
    assert r["cells"] == 56 and r["empty"] == 54
    assert np.asarray(r["counts_x_y"]).sum() == 2
    assert r["cell_size_m"] == pytest.approx([.05, .04])


def test_ties_are_not_fabricated_as_strict_orderings():
    layouts = np.array([[[0, 0], [5e-7, 1], [1, 2]]])
    assert order_counts(layouts, 0) == {"tie_within_1um": 1}
    assert order_counts(layouts, 1) == {"green_block < blue_block < red_block": 1}


def test_card_stage_holdout_example_is_not_an_actual_split():
    card = "For example hold out s01.\n| s01 | 2101 | 0–1 | 2 |\n"
    rows = [{"episode_index": i, "instruction": "bridge", **{f"object_position.{o}": [3.3, .8, .4]
             for o in ("green_block", "blue_block", "red_block")}} for i in range(2)]
    assert len(reported_stages(card, rows)) == 1
    assert resolve_training_ids("pai26-group6/toyblocks-v2") is None
    with pytest.raises(ValueError): reported_stages(card+"| s02 | 2102 | 1–2 | 2 |\n", rows)


def test_wide_specs_do_not_change_official_specs(tmp_path):
    from rdflib import Graph
    from data_verification.graph import CP
    config = inspect_config(EVAL_CONFIG)
    make_specs(tmp_path, config, pose_name="wide", include_other_axes=False, bins=(7, 8), minimum=3)
    graph = Graph().parse(tmp_path/"wide.ttl")
    assert {int(v) for v in graph.objects(None, CP.numCellW)} == {7}
    assert {int(v) for v in graph.objects(None, CP.numCellH)} == {8}
    assert {int(v) for v in graph.objects(None, CP.minEpisodesPerCell)} == {3}
    with pytest.raises(ValueError): make_specs(tmp_path, config, bins=(0, 8))
