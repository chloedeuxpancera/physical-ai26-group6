#!/usr/bin/env bash
#SBATCH --job-name=offline_eval
#SBATCH --output=slurm/logs/%x.%j.out
#SBATCH --account=coling-lehre
#SBATCH --partition=epyc-gpu
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=a100:1
#SBATCH --export=NONE
#
# usage: sbatch slurm/offline_eval.sbatch <job_name> [extra offline_eval.py args]

set -euo pipefail
JOB=$1; shift

module purge
source ~/pai_env.sh
export HF_HUB_OFFLINE=1

cd "$PAI/physical-ai26-group6"
source .venv/bin/activate

python -u scripts/training/offline_eval.py --run "outputs/train/$JOB" "$@"
