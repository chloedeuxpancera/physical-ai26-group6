#!/usr/bin/env bash
#SBATCH --job-name=looking_test
#SBATCH --output=slurm/logs/%x.%j.out
#SBATCH --account=coling-lehre
#SBATCH --partition=epyc-gpu
#SBATCH --time=6:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --gpus=a100:1
#SBATCH --export=NONE
#
# usage: sbatch slurm/looking_test.sbatch <job_name> [<job_name> ...] [--episodes A-B --out file.csv]

set -euo pipefail

module purge
source ~/pai_env.sh
export HF_HUB_OFFLINE=1

cd "$PAI/physical-ai26-group6"
source .venv/bin/activate

python -u scripts/training/looking_test.py --runs "$@"
