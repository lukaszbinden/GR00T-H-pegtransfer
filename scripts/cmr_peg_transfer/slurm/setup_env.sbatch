#!/bin/bash
# Builds the repo's uv environment (.venv, Python 3.10) inside the training container and fetches the
# backbone (nvidia/Cosmos-Reason2-2B, gated: needs HF_TOKEN of an account that accepted its license) into
# $WH/hf_home. Run once:  sbatch scripts/cmr_peg_transfer/slurm/setup_env.sbatch
#SBATCH --job-name=gr00th.setup
#SBATCH --partition=batch_short,batch,backfill
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --no-requeue
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.out
set -euo pipefail
source "${ENV_SH:-${SLURM_SUBMIT_DIR:-.}/scripts/cmr_peg_transfer/slurm/env.sh}"
mkdir -p "$WH/home" "$WH/hf_home" "$WH/torch_home"

srun --nodes=1 --ntasks=1 $CONTAINER_ARGS bash -c "$CONTAINER_ENV
  set -euo pipefail
  echo \"host \$(hostname), \$(nproc) cores, \$(free -g | awk '/Mem/{print \$2}') GB\"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sort | uniq -c
  ffmpeg -hide_banner -version | head -1
  ffmpeg -hide_banner -encoders 2>/dev/null | grep -E 'libx264|h264_nvenc|libopenh264' || echo 'no h264 encoder listed'
  $UV --version
  cd $REPO
  $UV sync --python 3.10 --locked
  $PY -c 'import torch, torchcodec, flash_attn, transformers, gr00t; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available(), torch.cuda.device_count(), \"transformers\", transformers.__version__, \"torchcodec\", torchcodec.__version__)'
  $PY -c 'from torchcodec.decoders import VideoDecoder; print(\"torchcodec decoder import ok\")'
  if [ -n \"\${HF_TOKEN:-}\" ]; then echo 'HF_TOKEN is set'; else echo 'HF_TOKEN is not set'; fi
  $PY -c '
from huggingface_hub import snapshot_download
p = snapshot_download(\"nvidia/Cosmos-Reason2-2B\")
print(\"backbone at\", p)
'
  du -sh $WH/hf_home/hub/* $REPO/.venv
"
echo "setup done"
