#!/usr/bin/env bash
# Bootstrap an empty GPU pod from the source archive.
set +x
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
require_secret() {
    local key="$1" value
    if [[ -z "${!key:-}" ]]; then
        [[ -t 0 ]] || { echo "Set $key as a pod secret." >&2; exit 1; }
        read -rs -p "Enter $key (hidden): " value
        printf '\n'
        [[ -n "$value" ]] || { echo "Missing $key" >&2; exit 1; }
        export "$key=$value"
    fi
}

mode="${1:-plan}"
case "$mode" in
    phase1) shift; exec bash cmopd/pod/phase1.sh "$@" ;;
    plan) exec python3 -m cmopd.two plan ;;
    phase2|pb)
        shift
        case "${1:-plan}" in
            plan|--help|-h) exec python3 -m "cmopd.$mode" "$@" ;;
            launch|spot)
                if [[ "$mode" == phase2 && "$1" == spot ]]; then
                    echo "Use phase2 launch" >&2
                    exit 2
                fi
                mode_name="$1"
                shift
                if [[ "$mode_name" == spot ]]; then
                    set -- --public-backup "$@"
                fi
                if [[ "$mode" == pb && " $* " == *" --public-backup "* ]]; then
                    echo "Public HF backup enabled. Save a separate strong password for all future pods."
                    require_secret PB_BACKUP_PASSWORD
                    [[ ${#PB_BACKUP_PASSWORD} -ge 16 ]] || { echo "Use at least 16 characters" >&2; exit 1; }
                fi
                require_secret HF_TOKEN
                if [[ " $* " != *" --no-wandb "* ]]; then
                    require_secret WANDB_API_KEY
                fi
                mkdir -p logs
                nohup bash cmopd/pod/two.sh "$mode" all "$@" </dev/null >>"logs/$mode.log" 2>&1 &
                echo "Started $mode launcher (PID $!). Follow with tail -f logs/$mode.log"
                exit 0
                ;;
            all|smoke)
                mkdir -p logs
                exec 9>"logs/$mode.lock"
                if command -v flock >/dev/null && ! flock -n 9; then
                    echo "Another $mode launcher is running." >&2
                    exit 1
                fi
                ;;
            *) echo "Use $mode {plan|smoke|all|launch}" >&2; exit 2 ;;
        esac
        ;;
    extend)
        shift
        case "${1:-plan}" in
            plan|--help|-h) exec python3 -m cmopd.extend "$@" ;;
            all|smoke|upload) ;;
            *) echo "Use extend {plan|smoke|all|upload}" >&2; exit 2 ;;
        esac
        ;;
    scale3b)
        shift
        case "${1:-plan}" in
            plan|--help|-h) exec python3 -m cmopd.scale "$@" ;;
            smoke|teachers|train|probe|eval|all|upload) ;;
            *) echo "Use scale3b {plan|smoke|teachers|train|probe|eval|all|upload}" >&2; exit 2 ;;
        esac
        ;;
    restore|smoke|preflight|train|probe|eval|benchmarks|all) shift ;;
    *) echo "Usage: bash cmopd/pod/two.sh {plan|phase1|phase2|pb|extend|scale3b|restore|smoke|preflight|train|probe|eval|benchmarks|all} [--no-wandb] [--output PATH]" >&2; exit 2 ;;
esac
export PATH="$PWD/.pod-tools/bin:$PATH"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-500}"
export UV_LINK_MODE=copy
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/.cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$PWD/.cache/python}"
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export WANDB_PROJECT="${WANDB_PROJECT:-c-mopd}"
export RAY_ADDRESS=local
# FlashInfer infers /usr from the /usr/bin/nvcc symlink on some pod images.
# Keep the compiler, headers and linker paths together for JIT sampling.
if [[ -z "${CUDA_HOME:-}" && -z "${CUDA_PATH:-}" && -x /usr/local/cuda/bin/nvcc && -f /usr/local/cuda/include/cuda_runtime.h ]]; then
    export CUDA_HOME=/usr/local/cuda
    export PATH="$CUDA_HOME/bin:$PATH"
fi
if [[ ! -x .venv/bin/python || ! -f .venv/.two-ready || uv.lock -nt .venv/.two-ready ]]; then
    (unset PB_BACKUP_PASSWORD; bash cmopd/pod/setup.sh "$mode")
    touch .venv/.two-ready
fi
if [[ ! -x .venv-bfcl/bin/python || ! -f .venv-bfcl/.two-ready ]]; then
    (
        unset WANDB_API_KEY HF_TOKEN HUGGING_FACE_HUB_TOKEN PB_BACKUP_PASSWORD
        uv venv --python 3.12 --allow-existing .venv-bfcl
        uv pip install --python .venv-bfcl/bin/python 'bfcl-eval==2026.3.23' 'soundfile==0.14.0'
        .venv-bfcl/bin/python -m cmopd.bfcl prompts >/dev/null
        touch .venv-bfcl/.two-ready
    )
fi

if [[ "$mode" == extend || "$mode" == pb || "$mode" == phase2 ]]; then
    require_secret HF_TOKEN
    if [[ "$1" == all && " $* " != *" --no-wandb "* ]]; then
        require_secret WANDB_API_KEY
    fi
    if [[ "$mode" == pb && " $* " == *" --public-backup "* ]]; then
        require_secret PB_BACKUP_PASSWORD
    else
        unset PB_BACKUP_PASSWORD
    fi
    source .venv/bin/activate
    if [[ "$mode" == phase2 ]]; then
        trap 'echo "Phase 2 exit code $?"' EXIT
        python -u -m cmopd.phase2 "$@"
        exit 0
    fi
    exec python -u -m "cmopd.$mode" "$@"
fi
if [[ "$mode" == scale3b ]]; then
    if [[ "$1" == upload ]]; then
        require_secret HF_TOKEN
    elif [[ "$1" != smoke && "$1" != probe && " $* " != *" --no-wandb "* ]]; then
        require_secret WANDB_API_KEY
    fi
    source .venv/bin/activate
    exec python -m cmopd.scale "$@"
fi
require_secret HF_TOKEN
if [[ "$mode" != restore && "$mode" != probe && "$mode" != preflight && " $* " != *" --no-wandb "* ]]; then
    require_secret WANDB_API_KEY
fi
source .venv/bin/activate
if [[ "$mode" == benchmarks ]]; then
    exec python -m cmopd.benchmarks run "$@"
fi
exec python -m cmopd.two "$mode" "$@"
