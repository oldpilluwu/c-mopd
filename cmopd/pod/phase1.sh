#!/usr/bin/env bash
# Frozen KL probes only. No training environment, HF writes or optimizer state.
set +x
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

secret() {
    local key="$1" value
    [[ -n "${!key:-}" ]] && return
    [[ -t 0 ]] || { echo "Set $key in the pod environment." >&2; exit 1; }
    read -rs -p "Enter $key (hidden): " value
    printf '\n'
    [[ -n "$value" ]] || { echo "Missing $key" >&2; exit 1; }
    export "$key=$value"
}

mode="${1:-plan}"
case "$mode" in
    plan|--help|-h) exec python3 -m cmopd.phase1 "$@" ;;
    launch|all|smoke) shift ;;
    *) echo "Use phase1.sh {plan|launch|smoke|all}" >&2; exit 2 ;;
esac
secret HF_TOKEN
if [[ "$mode" != smoke && " $* " != *" --no-wandb "* ]] || [[ " $* " == *" --resume-run "* ]]; then
    secret WANDB_API_KEY
fi
mkdir -p logs
if [[ "$mode" == launch ]]; then
    nohup bash cmopd/pod/phase1.sh all "$@" </dev/null >>logs/phase1.log 2>&1 &
    echo "Started Phase 1 (PID $!). Follow with tail -f $PWD/logs/phase1.log"
    exit 0
fi
exec 9>logs/phase1.lock
flock -n 9 || { echo "Another Phase 1 process is running." >&2; exit 1; }
trap 'echo "Phase 1 exit code $?"' EXIT
echo "Phase 1 started $(date -u)"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv
df -h .
export PATH="$PWD/.pod-tools/bin:$PATH"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-500}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/.cache/python}"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-300}"
export WANDB_PROJECT="${WANDB_PROJECT:-c-mopd}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
(
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN WANDB_API_KEY
    if ! command -v uv >/dev/null; then
        python3 -m pip install --disable-pip-version-check --target "$PWD/.pod-tools" 'uv==0.14.0'
    fi
    uv --no-config venv --allow-existing --python 3.12 .venv-phase1
    uv --no-config pip install --python .venv-phase1/bin/python --torch-backend=cu130 -r cmopd/pod/phase1-requirements.txt
    .venv-phase1/bin/python -m pytest -q cmopd/tests/test_phase1.py
)
.venv-phase1/bin/python -m cmopd.phase1 "$mode" "$@"
