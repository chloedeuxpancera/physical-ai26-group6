"""Merge local LeRobot datasets into one (episodes renumbered in the given order).

usage: python scripts/training/merge_datasets.py <out_name> <name> [<name> ...]
e.g.   python scripts/training/merge_datasets.py toyblocks-v23 toyblocks-v2 toyblocks-v3-revised
"""

import json
import os
import sys
from pathlib import Path

from lerobot.datasets.aggregate import aggregate_datasets

out_name, names = sys.argv[1], sys.argv[2:]
user = os.environ["HF_USER"]
root = Path("datasets") / user
out = root / out_name
if out.exists():
    sys.exit(f"{out} exists")

aggregate_datasets(
    repo_ids=[f"{user}/{n}" for n in names],
    aggr_repo_id=f"{user}/{out_name}",
    roots=[root / n for n in names],
    aggr_root=out,
)

# record where the merged episodes come from (dataset, commit, episode range)
sources, start = [], 0
for n in names:
    info = json.loads((root / n / "meta/info.json").read_text())
    meta = root / n / ".cache/huggingface/download/meta/info.json.metadata"
    commit = meta.read_text().splitlines()[0] if meta.exists() else ""
    sources.append({"dataset": n, "commit": commit, "episodes": [start, start + info["total_episodes"] - 1]})
    start += info["total_episodes"]
(out / "sources.json").write_text(json.dumps(sources, indent=2))
print(json.dumps(sources, indent=2))
