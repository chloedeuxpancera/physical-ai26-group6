#!/usr/bin/env bash
#SBATCH --job-name=pai_train
#SBATCH --output=slurm/logs/%x.%j.out
#SBATCH --account=coling-lehre
#SBATCH --partition=epyc-gpu
#SBATCH --time=47:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=6G
#SBATCH --gpus=a100:1
#SBATCH --export=NONE
#
# usage: sbatch slurm/train.sbatch <policy_type> <dataset_name> <job_name> [extra lerobot-train args]
# <policy_type> can also be a pretrained_model folder to fine-tune from it.
# Resubmitting with the same job_name resumes from the last checkpoint (e.g. after the time limit).
# Dataset must be downloaded on the login node first; afterwards: wandb sync outputs/train/<job>/wandb/offline-run-*

set -euo pipefail

if [ $# -lt 3 ]; then
    echo "usage: sbatch slurm/train.sbatch <policy_type> <dataset_name> <job_name> [extra args...]"
    exit 2
fi
POLICY=$1; DATASET=$2; JOB=$3; shift 3

module purge
source ~/pai_env.sh
export HF_HUB_OFFLINE=1      # compute nodes have no internet
export WANDB_MODE=offline
# torchcodec needs shared FFmpeg libs; the cluster modules are static builds
export LD_LIBRARY_PATH=$PAI/ffmpeg-shared/ffmpeg-n7.1.5-12-g1fdbca85aa-linux64-gpl-shared-7.1/lib:${LD_LIBRARY_PATH:-}

cd "$PAI/physical-ai26-group6"
source .venv/bin/activate

OUT=outputs/train/$JOB
DATA=datasets/$HF_USER/$DATASET
CFG=$OUT/checkpoints/last/pretrained_model/train_config.json
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-8} - 2 ))
TRAIN=lerobot-train
POLICY_ARG="--policy.type=$POLICY"
[ -d "$POLICY" ] && POLICY_ARG="--policy.path=$POLICY"
# custom policies live in scripts/training and need a wrapper that registers them
case $POLICY in act_aux|act_gw) TRAIN="python -u scripts/training/train_custom.py" ;; esac

mkdir -p "$OUT.meta"
{
    echo "=== $(date -Is) job=$SLURM_JOB_ID node=$(hostname)"
    echo "policy=$POLICY dataset=$DATA extra_args=$*"
    echo "repo_commit=$(git rev-parse HEAD) dirty=$(git status --porcelain --untracked-files=no | wc -l)"
    meta=$(ls "$DATA"/.cache/huggingface/download/meta/info.json.metadata 2>/dev/null || true)
    [ -n "$meta" ] && echo "dataset_commit=$(head -1 "$meta")"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
} >> "$OUT.meta/run_info.txt"

if [ -f "$CFG" ]; then
    echo "Resuming $JOB from $(readlink -f "$OUT/checkpoints/last")"
    $TRAIN --resume=true --config_path="$CFG" "$@"
else
    if [ -d "$OUT" ]; then
        echo "ERROR: $OUT exists but has no checkpoint (crashed before the first save?). Remove it or pick a new job_name."
        exit 1
    fi
    [ -d "$DATA" ] || { echo "ERROR: dataset not found at $DATA (download it on the login node first)"; exit 1; }

    $TRAIN \
        --dataset.repo_id="$HF_USER/$DATASET" \
        --dataset.root="$DATA" \
        --dataset.video_backend=torchcodec \
        "$POLICY_ARG" \
        --policy.device=cuda \
        --policy.push_to_hub=false \
        --output_dir="$OUT" \
        --job_name="$JOB" \
        --num_workers="$WORKERS" \
        --save_freq=10000 \
        --seed=1000 \
        --wandb.enable=true \
        --wandb.mode=offline \
        --wandb.project=pai26-toyblocks \
        "$@"
fi

# optimizer state is only needed to resume, so keep it for the newest checkpoint only
last=$(readlink -f "$OUT/checkpoints/last" || true)
for d in "$OUT"/checkpoints/[0-9]*; do
    [ -d "$d" ] || continue
    if [ "$(readlink -f "$d")" != "$last" ]; then rm -rf "$d/training_state"; fi
done

echo "ended"
