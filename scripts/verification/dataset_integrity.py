"""Streaming numeric integrity checks for LeRobot metadata/Parquet; no video IO."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def audit_dataset(root, batch_size=65536):
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    features = {k: v for k, v in info["features"].items() if v.get("dtype") != "video"}
    paths = sorted((root / "data").rglob("*.parquet"))
    if not paths:
        raise ValueError("No data Parquet shards")
    report = {"passed": False, "audit_complete": False, "errors": [], "shards": [], "columns": {},
              "orientation_fields": [k for k in features if any(s in k.lower() for s in ("orientation", "rotation", "quaternion", "object_pose", "quat."))]}
    errors = report["errors"]
    keys = ("episode_index", "frame_index", "index", "task_index", "timestamp")
    if set(keys) - set(features):
        errors.append("Required scalar frame/task keys are not declared")
        return report
    accum = {k: [] for k in keys}
    payload_keys = sorted(set(features) - {"episode_index", "index"})
    digests = defaultdict(hashlib.sha256)
    digest_complete = True
    counts = Counter()
    for path in paths:
        parquet = pq.ParquetFile(path)
        missing = sorted(set(features) - set(parquet.schema_arrow.names))
        report["shards"].append({"path": str(path.relative_to(root)), "rows": parquet.metadata.num_rows,
                                  "missing_declared_nonvideo_columns": missing})
        if missing:
            errors.append(f"{path.name}: missing declared columns {missing}")
            continue
        for batch in parquet.iter_batches(batch_size=batch_size, columns=sorted(features)):
            vectors = {}
            batch_valid = True
            for key, spec in features.items():
                arr = batch.column(batch.schema.get_field_index(key))
                width = int(np.prod(spec.get("shape", [1])))
                stat = report["columns"].setdefault(key, {"dtype": str(arr.type), "rows": 0,
                            "null_rows": 0, "null_elements": 0, "nonfinite_elements": 0, "wrong_width_rows": 0})
                stat["rows"] += len(arr)
                stat["null_rows"] += arr.null_count
                scalar_type = arr.type.value_type if (pa.types.is_list(arr.type) or pa.types.is_fixed_size_list(arr.type) or pa.types.is_large_list(arr.type)) else arr.type
                if spec.get("dtype") in ("float32", "float64", "int64", "int32") and scalar_type != pa.from_numpy_dtype(spec["dtype"]):
                    errors.append(f"{key}: actual dtype disagrees with declared metadata")
                    batch_valid = False
                if pa.types.is_list(arr.type) or pa.types.is_fixed_size_list(arr.type) or pa.types.is_large_list(arr.type):
                    lengths = pc.list_value_length(arr).to_numpy(zero_copy_only=False)
                    bad_width = int(np.count_nonzero(lengths != width))
                    stat["wrong_width_rows"] += bad_width
                    flat = pc.list_flatten(arr)
                    stat["null_elements"] += flat.null_count
                    values = flat.to_numpy(zero_copy_only=False)
                    if arr.null_count or bad_width or len(values) != len(arr)*width:
                        batch_valid = False
                        continue
                    values = values.reshape(len(arr), width)
                else:
                    values = arr.to_numpy(zero_copy_only=False)
                    if width != 1:
                        stat["wrong_width_rows"] += len(arr)
                        batch_valid = False
                if np.issubdtype(values.dtype, np.number):
                    nbad = int(np.count_nonzero(~np.isfinite(values)))
                    stat["nonfinite_elements"] += nbad
                    batch_valid &= not (nbad or arr.null_count)
                    vectors[key] = np.asarray(values).reshape(len(arr), -1)
                else:
                    errors.append(f"Unsupported numeric feature dtype: {key}")
                    batch_valid = False
            for key in keys:
                arr = batch.column(batch.schema.get_field_index(key))
                values = arr.to_numpy(zero_copy_only=False)
                if arr.null_count or not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
                    errors.append(f"Invalid scalar frame key/timestamp: {key}")
                    return report
                if key != "timestamp" and not np.issubdtype(values.dtype, np.integer):
                    errors.append(f"Frame/task IDs must have integer dtype: {key}")
                    return report
            ep = np.asarray(batch.column(batch.schema.get_field_index("episode_index")))
            counts.update(map(int, ep))
            for key in keys:
                accum[key].append(np.asarray(batch.column(batch.schema.get_field_index(key))))
            if batch_valid and all(k in vectors for k in payload_keys):
                # Stable row-major bytes across any Parquet shard/batch boundaries;
                # excludes episode/global IDs so copied episodes can be detected.
                payload = np.column_stack([vectors[k] for k in payload_keys]).astype("<f8", copy=False)
                for episode in np.unique(ep):
                    digests[int(episode)].update(payload[ep == episode].tobytes(order="C"))
            else:
                digest_complete = False
    for key, stat in report["columns"].items():
        if any(stat[k] for k in ("null_rows", "null_elements", "nonfinite_elements", "wrong_width_rows")):
            errors.append(f"{key}: missing/nonfinite values or wrong vector widths")
    if not accum["episode_index"]:
        errors.append("No readable frames")
        return report
    data = {k: np.concatenate(v) for k, v in accum.items()}
    ep, frame = data["episode_index"], data["frame_index"]
    if not len(ep):
        errors.append("Dataset contains no frames")
        return report
    order = np.lexsort((frame, ep))
    ids, starts, lengths = np.unique(ep[order], return_index=True, return_counts=True)
    duplicate_keys = int(np.count_nonzero((np.diff(ep[order]) == 0) & (np.diff(frame[order]) == 0)))
    noncontiguous = []
    for episode, start, length in zip(ids, starts, lengths):
        if not np.array_equal(frame[order[start:start+length]], np.arange(length)):
            noncontiguous.append(int(episode))
    global_ids = data["index"]
    duplicate_global = len(global_ids) - len(np.unique(global_ids))
    global_contiguous = bool(np.array_equal(np.sort(global_ids), np.arange(len(global_ids))))
    global_ordered = bool(np.array_equal(global_ids, np.arange(len(global_ids))))
    if duplicate_keys: errors.append("Duplicate episode/frame keys")
    if noncontiguous: errors.append("Missing/duplicate/noncontiguous episode frames")
    if duplicate_global or not global_contiguous: errors.append("Global frame indices are not unique and contiguous")
    if not global_ordered: errors.append("Global frame rows are out of order")
    timestamps = data["timestamp"]
    timestamp_bad = int(np.count_nonzero(~np.isclose(timestamps, frame/info["fps"], atol=1e-4, rtol=0)))
    if timestamp_bad: errors.append("Timestamps disagree with frame_index/fps beyond 0.1 ms")
    if len(ids) != info["total_episodes"] or len(ep) != info["total_frames"]:
        errors.append("Actual frame/episode counts disagree with meta/info.json")
    tasks = pq.read_table(root / "meta/tasks.parquet").to_pydict()
    texts = tasks.get("task", tasks.get("__index_level_0__"))
    task_ids = tasks.get("task_index", [])
    if texts is None or len(set(task_ids)) != len(task_ids): errors.append("Missing texts or duplicate task IDs")
    unknown_tasks = int(np.count_nonzero(~np.isin(data["task_index"], task_ids)))
    changing_tasks = [int(e) for e in ids if len(np.unique(data["task_index"][ep == e])) != 1]
    if unknown_tasks or changing_tasks: errors.append("Unknown task ID or changing task within an episode")
    meta_paths = sorted((root / "meta/episodes").rglob("*.parquet"))
    metadata_verified = False
    if meta_paths:
        desired = ["episode_index", "length", "dataset_from_index", "dataset_to_index", "tasks"]
        metadata = []
        for path in meta_paths:
            schema = pq.read_schema(path)
            metadata.extend(pq.read_table(path, columns=[k for k in desired if k in schema.names]).to_pylist())
        if len(metadata) != len(ids) or len({m["episode_index"] for m in metadata}) != len(metadata):
            errors.append("Episode metadata IDs/count mismatch")
        by_task = dict(zip(task_ids, texts or []))
        for m in metadata:
            e = m["episode_index"]
            actual = global_ids[ep == e]
            if m["length"] != counts.get(e): errors.append(f"Episode {e}: metadata length mismatch")
            if len(actual) and "dataset_from_index" in m:
                if int(actual.min()) != m["dataset_from_index"] or int(actual.max())+1 != m["dataset_to_index"]:
                    errors.append(f"Episode {e}: metadata global range mismatch")
                if not np.array_equal(np.sort(actual), np.arange(m["dataset_from_index"], m["dataset_to_index"])):
                    errors.append(f"Episode {e}: metadata range is not a contiguous episode")
            if len(actual) and "tasks" in m:
                observed = sorted({by_task.get(int(i), "<unknown>") for i in data["task_index"][ep == e]})
                if observed != sorted(m["tasks"]): errors.append(f"Episode {e}: metadata task text mismatch")
        metadata_verified = not any("metadata" in e for e in errors)
    groups = defaultdict(list)
    if digest_complete:
        for e, digest in digests.items(): groups[digest.hexdigest()].append(e)
    duplicates = [sorted(v) for v in groups.values() if len(v) > 1]
    if duplicates: errors.append("Duplicate complete numeric episode payloads")
    report.update({"passed": not errors, "audit_complete": True, "episodes": len(ids), "frames": len(ep),
        "episode_ids_contiguous": bool(np.array_equal(ids, np.arange(len(ids)))),
        "frames_per_episode": {"min": int(lengths.min()), "max": int(lengths.max())},
        "duplicate_episode_frame_keys": duplicate_keys, "noncontiguous_episode_ids": noncontiguous,
        "duplicate_global_indices": duplicate_global, "global_indices_contiguous": global_contiguous, "global_rows_ordered": global_ordered,
        "timestamp_mismatches": timestamp_bad, "timestamp_tolerance_seconds": 1e-4,
        "unknown_task_rows": unknown_tasks, "episodes_with_changing_task": changing_tasks,
        "episode_metadata_verified": metadata_verified,
        "numeric_trajectory_duplicate_check_complete": digest_complete,
        "duplicate_numeric_trajectory_groups": duplicates,
        "trajectory_digest_method": "SHA256 over stable row-major little-endian float64 numeric payload; excludes global/episode IDs and videos",
        "hf_declared_splits": info.get("splits"),
        "actual_policy_split": "not established by default HF storage split labels"})
    return report
