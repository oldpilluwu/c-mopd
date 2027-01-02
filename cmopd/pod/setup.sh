#!/usr/bin/env bash
# Run inside the Linux pod. No credentials are needed during installation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
unset WANDB_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN
if [[ "$(uname -s)" != Linux ]]; then
    echo "Run setup on the Linux GPU pod." >&2
    exit 1
fi

if ! command -v nvidia-smi >/dev/null; then
    echo "The pod needs access to the host NVIDIA driver." >&2
    exit 1
fi
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
df -h . /dev/shm

if ! command -v uv >/dev/null; then
    python3 -m pip install --disable-pip-version-check --target "$PWD/.pod-tools" 'uv==0.14.0'
    export PATH="$PWD/.pod-tools/bin:$PATH"
fi
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-500}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
uv sync --python 3.12 --frozen --all-packages --extra vllm --extra fsdp --extra test
source .venv/bin/activate
python - "${1:-}" <<'PY'
import sys
import torch
import vllm
import wandb
import huggingface_hub
import transfer_queue
import flash_attn
from verl.trainer.ppo.v1.trainer_base import PPOTrainer

print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, vLLM {vllm.__version__}, W&B {wandb.__version__}")
count = torch.cuda.device_count()
if sys.argv[1] == "benchmarks":
    if not count:
        raise SystemExit("No visible CUDA devices")
elif sys.argv[1] == "phase2":
    if count != 2:
        raise SystemExit(f"Expected two visible GPUs, detected {count}")
elif sys.argv[1] in ("scale3b", "extend", "pb"):
    if count not in (2, 4, 8):
        raise SystemExit(f"Expected two, four or eight visible GPUs, detected {count}")
elif count not in (4, 8):
    raise SystemExit(f"Expected four or eight visible GPUs, detected {count}")
for i in range(count):
    with torch.cuda.device(i):
        torch.ones(1, device="cuda", dtype=torch.bfloat16).item()
PY
python -m pytest -q cmopd/tests
if [[ "${1:-}" != benchmarks && "${1:-}" != scale3b && "${1:-}" != extend && "${1:-}" != pb && "${1:-}" != phase2 ]]; then
    python -m cmopd.run --prepare
fi
echo "Environment ready."
