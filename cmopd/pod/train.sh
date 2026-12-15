#!/usr/bin/env bash
# Pass credentials as pod secrets, or answer the hidden prompts.
set +x
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
mode="${1:-help}"
case "$mode" in
    smoke|teachers|study|upload|students|fusion|full-step) shift ;;
    *) echo 'Usage: bash cmopd/pod/train.sh {smoke|teachers|study|upload} [options] or {students|fusion|full-step} SEED ...' >&2; exit 2 ;;
esac
if [[ ! -x .venv/bin/python ]]; then
    echo "Run bash cmopd/pod/setup.sh first." >&2
    exit 1
fi
source .venv/bin/activate

require_secret() {
    local key="$1" value
    if [[ -n "${!key:-}" ]]; then
        return
    fi
    if [[ ! -t 0 ]]; then
        echo "Set $key in the pod's secret environment before starting a noninteractive job." >&2
        exit 1
    fi
    read -rs -p "Enter $key (hidden): " value
    printf '\n'
    [[ -n "$value" ]] || { echo "Missing $key" >&2; exit 1; }
    export "$key=$value"
}

if [[ "$mode" == upload ]]; then
    require_secret HF_TOKEN
    exec python -m cmopd.run --upload-only "$@"
fi
require_secret WANDB_API_KEY
export WANDB_PROJECT="${WANDB_PROJECT:-cmopd}"
# Fresh local Ray workers inherit credentials without putting them in Hydra config.
export RAY_ADDRESS=local
args=(--execute --wandb)
case "$mode" in
    students|fusion|full-step)
        if [[ $# -eq 0 ]]; then
            echo "Specify student seeds, e.g. bash cmopd/pod/train.sh $mode 43 44" >&2
            exit 2
        fi
        if [[ "$mode" != students ]]; then
            args+=("--$mode")
        fi
        for seed in "$@"; do
            if [[ ! "$seed" =~ ^(0|[1-9][0-9]*)$ || ( "$mode" == students && "$seed" == 42 ) ]]; then
                echo 'Use nonnegative seeds. The students mode excludes the original seed 42.' >&2
                exit 2
            fi
        done
        for seed in "$@"; do
            python -m cmopd.run "${args[@]}" --teacher-seed 42 --seed "$seed"
        done
        exit 0
        ;;
    smoke)
        args+=(--smoke --only teacher_accuracy_gdpo --only teacher_format_gdpo
               --only smopd_forward_kl_top16 --only rollout_balanced_forward_kl_full_vocab
               --only alternating_step_reverse_kl_top16)
        ;;
    teachers|study)
        require_secret HF_TOKEN
        args+=(--upload-teachers)
        if [[ "$mode" == teachers ]]; then
            args+=(--only teacher_accuracy_gdpo --only teacher_format_gdpo)
        fi
        ;;
esac
exec python -m cmopd.run "${args[@]}" "$@"
