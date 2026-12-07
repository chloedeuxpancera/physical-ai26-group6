#!/usr/bin/env python3
"""Download only training JSON metadata, never checkpoint weights or credentials."""
import argparse
import json
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from verify_dataset import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="pai26-group6/act_v1_base")
    parser.add_argument("--revision", default="50cd1c1016607a25822601a5c0cdcd4016cb627b")
    parser.add_argument("--report", type=Path, default=Path("reports/data_verification/v1"))
    parser.add_argument("--authenticated", action="store_true")
    args = parser.parse_args()
    token = None if args.authenticated else False
    info = HfApi(token=token).model_info(args.repo, revision=args.revision, files_metadata=True)
    result = {"repo": args.repo, "requested_tag": "step-100000" if args.repo.endswith("act_v1_base") else None,
              "requested_revision": args.revision, "revision": info.sha, "files": []}
    for f in info.siblings:
        if f.rfilename.endswith("train_config.json") and (f.size is None or f.size < 1_000_000):
            path = Path(hf_hub_download(args.repo, f.rfilename, revision=info.sha,
                        local_dir=Path("datasets/model_metadata") / args.repo.split("/")[-1], token=token))
            config = json.loads(path.read_text())
            dataset = config.get("dataset", {})
            result["files"].append({"path": f.rfilename, "sha256": sha256(path),
                                    "dataset": {k: dataset.get(k) for k in ("repo_id", "episodes", "revision")},
                                    "steps": config.get("steps")})
    write_json(args.report / "training_configuration.json", result)
    print(f"Read {len(result['files'])} training configuration(s), model repository revision {info.sha}; no weights downloaded")


if __name__ == "__main__":
    main()
