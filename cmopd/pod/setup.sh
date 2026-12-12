#!/usr/bin/env bash
# Run inside the Linux pod. No credentials are needed during installation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
unset WANDB_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [[ "$(uname -s)" != Linux ]]; then
    echo "Run setup on the Linux GPU pod." >&2
    exit 1
fi

if ! command -v git >/dev/null || ! command -v nvidia-smi >/dev/null; then
    echo "The pod needs Git and access to the host NVIDIA driver." >&2
    exit 1
fi
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
df -h . /dev/shm

if ! command -v uv >/dev/null; then
    python3 -m pip install --disable-pip-version-check --target "$PWD/.pod-tools" 'uv==0.11.16'
    export PATH="$PWD/.pod-tools/bin:$PATH"
fi
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-500}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
uv sync --python 3.12 --frozen --all-packages --extra vllm --extra fsdp --extra test
source .venv/bin/activate
python - <<'PY'
import torch
import vllm
import wandb
import huggingface_hub
import transfer_queue
import flash_attn
from verl.trainer.ppo.v1.trainer_base import PPOTrainer

print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, vLLM {vllm.__version__}, W&B {wandb.__version__}")
if torch.cuda.device_count() != 8:
    raise SystemExit(f"Expected eight visible GPUs, detected {torch.cuda.device_count()}")
for i in range(8):
    with torch.cuda.device(i):
        torch.ones(1, device="cuda", dtype=torch.bfloat16).item()
PY
python -m pytest -q cmopd/tests
python -m cmopd.run --prepare
echo "Ready. Run bash cmopd/pod/train.sh smoke"
