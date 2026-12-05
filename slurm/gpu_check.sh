#!/usr/bin/env bash
#SBATCH --ntasks=1
#SBATCH --output=slurm/logs/log.%x.%j.out
#SBATCH --job-name=pai_gpu_check
#SBATCH --account=coling-lehre
#SBATCH --time=0:10:00
#SBATCH --partition=epyc-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --gpus=a100:1
#SBATCH --export=NONE

# --export=NONE means nothing from the login shell is inherited,
# so load uv, ffmpeg and the scratch paths explicitly.
module purge
source ~/pai_env.sh
export HF_HUB_OFFLINE=1        # compute nodes have no internet

cd "$PAI/physical-ai26-group6" || { echo "repo not found"; exit 1; }

# Use the venv directly: "uv run" may try to sync packages over the network.
source .venv/bin/activate

echo "== node: $(hostname)"
echo "== tools"
which uv ffmpeg python
python --version

echo "== driver"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || echo "nvidia-smi not available"

echo "== torch / cuda / video decoding"
python -u - <<'EOF'
import torch
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    x = torch.randn(4096, 4096, device="cuda")
    print("matmul ok:", (x @ x).shape)

import lerobot
print("lerobot import ok")

try:
    import torchcodec  # loads the shared FFmpeg libraries
    print("torchcodec ok", torchcodec.__version__)
except Exception as e:
    print("torchcodec FAILED -> use --dataset.video_backend=pyav:", repr(e)[:300])

try:
    import av
    print("pyav ok", av.__version__)
except Exception as e:
    print("pyav FAILED:", repr(e)[:300])
EOF

echo "ended"