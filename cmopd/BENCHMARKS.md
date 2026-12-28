# API-Bank and BFCL v4 with the saved seed-42 models

This is an evaluation-only run. It restores Qwen2.5-1.5B-Instruct, both specialists and the five private final students. It never trains or uploads weights. The source revisions and weight metadata are pinned on first use in `checkpoints/benchmarks/models/sources.json`. Keep this file with the results.

## Run on a fresh pod

Use the [Linux pod prerequisites](TWO_TEACHER.md#start-from-an-empty-workspace) with a CUDA 13 compatible driver. Evaluation uses one model per GPU. Four H200s process eight models in two waves. Set a read-only `HF_TOKEN` with access to all seven private repositories and a `WANDB_API_KEY` as pod secrets, or enter them at the hidden prompts. Put the checkout on persistent storage.

```bash
cd /workspace
git clone --depth 1 --branch master https://github.com/oldpilluwu/c-mopd.git
cd c-mopd
export WANDB_ENTITY=fawwazamin29-university-of-dhaka
bash cmopd/pod/two.sh benchmarks --smoke --no-wandb && \
  bash cmopd/pod/two.sh benchmarks
```

Smoke checks one example per category and model with a 128-token cap. The second command evaluates both benchmarks with a 1,024-token cap. Each prompt gets one greedy response and eight independent samples at temperature 1 and top-p 1. Sampling seeds are shared across models. The base tokenizer and chat template are used throughout.

- Add `--no-wandb` to the second command for local results only. Otherwise it logs scalar metrics to the `c-mopd` project after generation.
- To run just one benchmark, append `--benchmark api-bank` or `--benchmark bfcl-v4`. Each selection has its own directory. Choose one selection and reuse it to resume.
- Rerunning the same command skips finished model/benchmark pairs. A partially generated pair restarts. Change `--output` to start fresh when changing the models, prompts or decoding.

## Check completion and read results

```bash
ROOT=checkpoints/benchmarks/study/both
find "$ROOT/eval" -name metrics.json | wc -l   # expect 16
ls -lh "$ROOT"/{comparison.csv,paired.json}
grep -E '^(metric,|api-bank/all/(single_)?exact/|bfcl-v4/combined/ast/)' "$ROOT/comparison.csv"
tar -czf benchmarks-results.tar.gz -C checkpoints/benchmarks models/sources.json data study/both
```

Keep the archive before deleting the pod. The CSV has one column per model. Scores are fractions. Greedy uses the deterministic answer, avg@8 is the fraction of eight sampled answers that pass, and pass@8 is the fraction of prompts with any successful sample. Greedy is excluded from both sampled metrics. Each model directory retains the prompts, raw outputs, decoding settings and item-level scores. `paired.json` reports differences with 95% intervals from 2,000 paired prompt resamples. These describe uncertainty across prompts for one seed. The intervals for `all` use equal prompt weights. They do not cover the category-weighted BFCL combined score.

### API-Bank

The [ToolRL data](https://github.com/qiancheng0/ToolRL/tree/8cee13ec0ca72f0461da372a93a6fd8140dbb840/benchmarks/API-Bank) are hash-checked. L1 has 399 examples, L2 has 67 and L3 has 131. Overall accuracy counts each of the 597 prompts once.

- `api-bank/all/exact/greedy` uses the [TRL experiment's matching rule](https://github.com/oldpilluwu/mopd/blob/1e3678672dca6214c7fe847069373bb3872f8650/benchmark_eval.py#L138-L143). Any decoded call with the correct tool and entire argument dictionary passes. A missing tool name fails.
- `api-bank/all/single_exact/greedy` additionally requires exactly one call as instructed in the prompts. Report this alongside exact to detect extra calls. The other diagnostics include correct tool, multiple calls, and invalid outputs.
- Compare exact matching with [SMOPD Appendix F](https://arxiv.org/html/2608.03092v2#A6). The paper's headline API-Bank number includes a second semantic grading stage.

### Optional semantic grading

```bash
.venv/bin/python -m cmopd.judge "$ROOT"          # dry run, prints pending counts
# Only after configuring API_BANK_JUDGE_BASE_URL and accepting the provider's cost and data handling
.venv/bin/python -m cmopd.judge "$ROOT" --send
```

The second command sends the dialogue, reference and parsed calls for each greedy exact failure to your HTTPS OpenAI-compatible provider. It uses `API_BANK_JUDGE_KEY` or prompts securely. The default model is `qwen3.7-plus`. Select a different judge with `--model` and disclose that choice. Exact successes are retained. Malformed predictions are represented by an empty list. The judge instructions and JSON output are adapted from the paper's protocol, so this is an approximation. No sampled answer is submitted. Verdicts are cached under each model by request hash. Invalid judge replies halt scoring. Rerun to resume. Completed results go to a separate `judged.csv` with judge identity, counts and accuracy. Archive that file before trying another judge.

### BFCL

`bfcl-v4/combined/ast/greedy` covers ten single-turn function-calling categories with 2,501 prompts. The official `bfcl-eval==2026.3.23` AST checker evaluates the decoded calls. Following [SMOPD Appendix G](https://arxiv.org/html/2608.03092v2#A7), the combined score averages live and non-live scores equally. Live weights prompts equally. Non-live averages simple, multiple, parallel and parallel-multiple equally. Simple gives equal weight to Python, Java and JavaScript. `bfcl-v4/all/ast/greedy` is the unweighted prompt average. Neither metric covers the entire BFCL leaderboard.

The parser accepts plain JSON, JSON arrays, newline-separated calls and tagged tool blocks. It rejects malformed calls and duplicate JSON keys. `tagged_ast` and `tagged_invalid` retain the old one-block parser as diagnostics. The single-turn prompt in `toolrl_prompt.py` adapts the [ToolRL formatter](https://github.com/qiancheng0/ToolRL/blob/8cee13ec0ca72f0461da372a93a6fd8140dbb840/benchmarks/BFCL/rlla_qwen.py) via the [TRL version](https://github.com/oldpilluwu/mopd/blob/1e3678672dca6214c7fe847069373bb3872f8650/vendor/toolrl_prompt.py) under [Apache 2.0](../LICENSE). It retains system context and returns tokenizer-ready messages.

## Rescore the original BFCL archive on CPU

The old 1,000-prompt study used four categories and a different prompt. Its saved answers can only measure that subset. Point `--from-eval` at the extracted directory containing `<model>/bfcl/scores.json`. The command reads existing answers and writes a separate `bfcl-rescored` directory. It uses no Hub credentials, GPU, judge or W&B.

```bash
# Skip the first two commands if the pod environments are already installed.
uv venv --python 3.12 .venv-bfcl
uv pip install --python .venv-bfcl/bin/python 'bfcl-eval==2026.3.23' 'soundfile==0.14.0' numpy
.venv-bfcl/bin/python -m cmopd.benchmarks rescore --from-eval /path/to/eval
```

Use `CMOPD_BFCL_PYTHON` to point to a different BFCL interpreter. To check both datasets without running a model, use `python -m cmopd.benchmarks prepare` in the scoring environment.
