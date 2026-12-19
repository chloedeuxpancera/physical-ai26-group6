#!/usr/bin/env bash
# Upload a checkpoint to $HF_USER/<job_name> and log it in experiments.md. Run on the login node.
# usage: slurm/upload_checkpoint.sh <job_name> [step|last] ["notes"]
set -euo pipefail

JOB=$1; STEP=${2:-last}; NOTES=${3:-}

source ~/pai_env.sh
cd "$PAI/physical-ai26-group6"
source .venv/bin/activate

python - "$JOB" "$STEP" "$NOTES" <<'EOF'
import json, sys, datetime, os
from pathlib import Path
from huggingface_hub import HfApi

job, step, notes = sys.argv[1:4]
out = Path("outputs/train") / job
ckpt_dir = (out / "checkpoints" / step).resolve()  # "last" is a symlink to the newest step
model_dir = ckpt_dir / "pretrained_model"
if not model_dir.is_dir():
    sys.exit(f"no checkpoint at {model_dir}")
step_nr = int(ckpt_dir.name)

cfg = json.loads((model_dir / "train_config.json").read_text())
policy_type = cfg["policy"]["type"]

# custom ACT variants are uploaded as plain ACT so the rollout needs no extra code
if policy_type in ("act_aux", "act_gw"):
    import subprocess
    export_dir = out.parent / f"{job}.meta" / "export" / f"{step_nr:06d}"
    subprocess.run([sys.executable, "scripts/training/export_to_act.py", str(model_dir), str(export_dir)], check=True)
    model_dir = export_dir
    policy_type = f"act ({policy_type})"

dataset_commit = ""
info_file = out.parent / f"{job}.meta" / "run_info.txt"
if info_file.exists():
    for line in info_file.read_text().splitlines():
        if line.startswith("dataset_commit="):
            dataset_commit = line.split("=", 1)[1][:7]

repo = f"{os.environ['HF_USER']}/{job}"
api = HfApi()
api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
commit = api.upload_folder(
    repo_id=repo, repo_type="model", folder_path=str(model_dir),
    commit_message=f"{job} step {step_nr}",
)
tag = f"step-{step_nr:06d}"
api.create_tag(repo, tag=tag, revision=commit.oid, repo_type="model", exist_ok=True)
print(f"uploaded {repo}@{commit.oid} (tag {tag})")

# short local name; the Datasets table in experiments.md maps it to the source on the Hub
dataset = cfg["dataset"]["repo_id"].split("/")[-1] + (f"@{dataset_commit}" if dataset_commit else "")
row = [
    datetime.date.today().isoformat(), job, policy_type, dataset,
    str(step_nr), f"`{repo}@{commit.oid[:7]}` ({tag})", "", "", "", notes,
]
with open("experiments.md", "a") as f:
    f.write("| " + " | ".join(row) + " |\n")
print("added row to experiments.md")
EOF
