# Scaling the two-teacher study to 3B

The main question is whether the gap between rollout-balanced MOPD and simultaneous SMOPD changes with model size. Compare full-vocabulary forward KL for both methods. At 3B, also compare reverse KL with the student selecting the top 16 tokens for both methods. [SMOPD Table 1](https://arxiv.org/html/2608.03092v2#S4) also uses Qwen2.5-3B-Instruct for RLLA.

## Start on the two-H200 benchmark pod

Wait for the 1.5B evaluation to finish and save its archive before using the same GPUs. Use the existing checkout and environment. For a new pod, follow the [Linux prerequisites and clone instructions](TWO_TEACHER.md#start-from-an-empty-workspace) with two, four or eight visible H200s. The launcher installs the locked environments when needed. Run in tmux.

```bash
cd /workspace/c-mopd
git pull --ff-only
nvidia-smi
df -h /workspace
bash cmopd/pod/two.sh scale3b plan
export WANDB_ENTITY=fawwazamin29-university-of-dhaka
mkdir -p logs
set -o pipefail
bash cmopd/pod/two.sh scale3b all --weights-only 2>&1 | tee -a logs/scale3b.log
```

**Choose storage mode before starting.** The command above stores Hugging Face exports at every measurement step. Allow roughly 300–350 GB free for the experiment after environment setup. This estimate includes 32 exports across smoke and study, the base weights and diagnostics. Completed training jobs are skipped on restart. With `--weights-only`, an interrupted job restarts at step zero. The replays still measure live optimizer updates.

For resumable training, omit `--weights-only` and budget roughly 1.5 TB for additional FSDP and AdamW checkpoints. These are planning estimates. Check actual space after smoke. Keep the same training settings, output path and GPU count on restart. The training manifest guards against switching checkpoint modes mid-study. Use `--output /path/to/volume` to change the parent of `two-teacher-3b`.

The public base model is downloaded once and pinned in `models/sources.json`. Set `CMOPD_3B_BASE_REVISION` before the first run to request a particular commit. Smoke is local only. Full training and evaluation use the W&B group `scale-3b-study-seed-42`. The launcher prompts for the W&B key if needed. Add `--no-wandb` to keep the entire run local. Uploading weights is a separate command.

## Two-GPU initialization

On two GPUs, the launcher defaults to `NCCL_NVLS_ENABLE=0` for the training workers and gradient probes. Some H200 pods fail during FSDP parameter synchronization with CUDA error 401 when NCCL tries to bind NVLink SHARP multicast memory. This setting disables [NVLink SHARP offload](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-nvls-enable) while keeping both GPUs active. An explicit environment setting takes precedence. If you encountered this error, export `NCCL_NVLS_ENABLE=0` and repeat the same command with the same flags. Keep the existing checkpoint directory.

## What runs

1. Smoke trains each of eight jobs for two updates, checks probes and evaluates a small sample. The smoke tree has its own specialists. A failure stops the sequence.
2. The study trains two new specialists from the [3B base](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) with accuracy/format weights of 90/10 and 10/90. Both use the same verified ToolRL RLLA data as the smaller run.
3. All six students start from the same base. They cover balanced GDPO, full forward KL with SMOPD and rollout-balanced MOPD, forward KL SMOPD over the mixed teachers' top 16 tokens, and the two student-selected reverse KL runs below.
4. Each study job uses seed 42, 150 updates, a learning rate of 1e-6, 32 prompts and eight responses per update. Each of two GPUs handles 128 responses with dynamic microbatches. The distillation loss averages over valid response tokens.
5. Gradient probes measure the initial model and the five distilled students at steps 50, 100 and 150. Two GPUs divide the same 256 sample seeds between them. Twelve clipping and AdamW comparisons cover the full forward and student-selected reverse pairs at updates 0, 50 and 100.
6. All nine models receive greedy, avg@8 and pass@8 evaluations on RLLA (80), API-Bank (597) and BFCL v4 AST (2,501). [Benchmark definitions](BENCHMARKS.md) apply. Semantic judging remains optional.

For separate stages, replace `all` with `smoke`, `teachers`, `train`, `probe` or `eval`. Training includes teacher jobs and an initial probe. Follow standalone training with `probe` and `eval` for the remaining measurements. Running `all` again reuses completed work. Earlier seven- and nine-job 3B manifests can be reused with the same settings. Old files remain on disk and can raise the file counts below. The new comparison only includes the current models.

## Reverse KL with student-selected tokens

At each response position, take the 16 highest logits from the current student. Restrict both distributions to those token IDs and renormalize each to sum to one. Compute KL(student || target).

| Run | Who selects the 16 tokens? | Target before restriction |
|---|---|---|
| `smopd_reverse_kl_top16` | Student | Equal mean of both teachers' full probability distributions |
| `rollout_balanced_reverse_kl_top16` | Student | One teacher per rollout, balanced across the global batch |

These runs isolate teacher routing under the same token selection rule. The teacher mixture is arithmetic, so averaging single-teacher reverse KL gradients need not recover the simultaneous gradient. The probe measures this difference on fixed student prefixes.

Read `rollout_balanced_reverse_kl_top16_minus_smopd_reverse_kl_top16` in `paired.json` for this comparison. The existing 1.5B study lacks the student-selected pair, so `scaling.csv` continues to compare the full forward pair across sizes.

## Verify and compare

```bash
ROOT=checkpoints/two-teacher-3b/study/seed_42
find "$ROOT" -name completed | wc -l                # 8
find "$ROOT/probes" -name report.json | wc -l      # 16
find "$ROOT" -name comparison.json | wc -l         # 12
find "$ROOT/eval" -name metrics.json | wc -l       # 27
ls -lh "$ROOT"/{comparison.csv,paired.json}
.venv/bin/python -m cmopd.scale_compare checkpoints/benchmarks/study/both "$ROOT"
```

The final command uses the saved 1.5B and 3B responses and writes `scaling.csv`. If the 1.5B results are elsewhere, pass the extracted folder containing `eval/` as the first argument. Add `--rlla /path/to/original/seed_42` for the original 71 RLLA tool-call items. The old 1,000-item BFCL subset has different prompts and cannot stand in for BFCL v4 AST.

Scores are fractions. Each signed gap is MOPD minus SMOPD. The change is the 3B gap minus the 1.5B gap. Positive change favors MOPD relative to SMOPD as scale increases. Compare absolute gaps separately to assess closeness. The 95% interval resamples the same prompts across four outputs 2,000 times within categories and preserves the BFCL category weights. This measures prompt uncertainty for one training seed. Compare within-size differences first because the GPU count can also affect training. Two sizes and one seed cannot establish asymptotic equivalence.

## Save before terminating the pod

```bash
tar -czf /workspace/scale3b-results.tar.gz --exclude='*.pt' --exclude='*.safetensors' \
  --exclude='wandb' --exclude='huggingface' -C checkpoints/two-teacher-3b models/sources.json study/seed_42
```

Download this archive. It omits model weights, raw probe tensor dumps and optimizer states. For a separate private backup of the two final teachers and six final students, use a Hugging Face write token with the intended account.

```bash
unset HF_TOKEN
bash cmopd/pod/two.sh scale3b upload
```

Verify eight upload receipts under the study directory before retiring the pod. Repository names start with `c-mopd-3b-`. The upload command checks repository privacy and file sizes. Training never publishes checkpoints automatically.
