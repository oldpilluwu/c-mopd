# Colocated multi-teacher on-policy distillation

[Phase 2 training and efficiency comparison of PB-MOPD and SMOPD on two B200s](PHASE2.md)

[Phase 1 frozen 3B gradient experiments A and B on one H200 or two B200s](PHASE1.md)

This study uses [verl at bb7ae42](https://github.com/verl-project/verl/tree/bb7ae42ac4a935d43973ac60b1470db97e08dc49) and the [SMOPD RLLA recipe](https://arxiv.org/html/2608.03092v2#A1). Run commands from the repository root. The new two-teacher study supports a single Linux node with four or eight visible H200s, a driver compatible with the locked CUDA stack, sufficient checkpoint space, and access to the Qwen model and ToolRL files or their local caches.

## Run eight prompt-balanced students on two H200s

Use the [PB-MOPD guide](PB.md) for a fresh pod. Run `bash cmopd/pod/two.sh pb launch` from this checkout to restore the four pinned teachers, smoke test and run both objectives at 1.5B and 3B with seeds 42 and 43.

## Complete the two-teacher comparison on two H200s

Run `bash cmopd/pod/two.sh extend all` to restore the existing teachers and launch the [11 additional students](EXTENSION.md). This includes student-selected reverse KL with averaged teacher logits at both sizes and a second training seed at 3B.

## Scale the two-teacher study to 3B

Use the [3B scaling guide](SCALE_3B.md) for a fresh pair of 3B specialists, six student runs including student-selected reverse KL, and a paired forward-KL comparison across model sizes. Start with `bash cmopd/pod/two.sh scale3b plan`. This workflow supports two, four or eight visible GPUs.

## Evaluate the saved models

Use the [API-Bank and BFCL guide](BENCHMARKS.md) to benchmark all eight models from Hugging Face or rescore the original BFCL archive on CPU.

## Fresh pod for the seed-42 two-teacher experiments

Use the [two-teacher pod guide](TWO_TEACHER.md) and `bash cmopd/pod/two.sh all` to restore the private specialists, run smoke checks and launch the five comparisons. The older commands below train new teachers.

## Original study quick start

Use a Linux pod with Git, Python 3 and pip or uv, a CUDA 13 compatible host driver, and a persistent volume with room for the model caches and checkpoints. Run setup in a directory on that volume. The scripts use one node with eight visible GPUs. If the GitHub repository is private, authenticate Git on the pod first.

```bash
git clone --depth 1 --branch master https://github.com/oldpilluwu/c-mopd.git
cd c-mopd
bash cmopd/pod/setup.sh
bash cmopd/pod/train.sh smoke
bash cmopd/pod/train.sh study
```

Setup installs the locked environment, checks CUDA, runs the CPU tests and verifies ToolRL. The smoke command runs five two-update jobs and logs them to W&B without uploading models. The study command runs all 13 experiments sequentially, starting with the two teachers. Use a persistent terminal such as tmux for long jobs.

| Pod secret or variable | Purpose |
|---|---|
| `WANDB_API_KEY` | W&B API key for training |
| `HF_TOKEN` | Hugging Face token with permission to create and write private models |
| `WANDB_PROJECT` | Optional project name, defaults to `cmopd` |
| `WANDB_ENTITY` | Optional W&B user or team |

Set secrets through the pod provider or use the hidden prompts in an interactive terminal. Unattended jobs require the environment variables. Keep keys out of commands, Git files and Hydra overrides. The launcher removes the Hub token from training subprocesses. W&B receives the experiment configuration and verl metrics, including validation results, alongside local console and JSONL logging. Each experiment uses a saved W&B run ID and the group `study-seed-42` or `smoke-seed-42` by default.

To run just the specialists, use `bash cmopd/pod/train.sh teachers`. Run `study` later with the same output path and seed to skip completed runs and continue. You can pass `--output /workspace/experiments --seed 42` to each command.

After each specialist finishes, the launcher publishes its final HF weights, configuration and tokenizer to a private model repo in the account identified by the token. The default names are `c-mopd-teacher-accuracy-seed-42` and `c-mopd-teacher-format-seed-42`. Repeating a seed from a new output directory can create a new revision in the same private repository. Public targets are refused. The launcher excludes optimizer state, intermediate checkpoints, smoke models, the baseline and students.

The launcher checks remote file sizes and records the commit ID in `hf_upload.json`. An upload failure leaves the local checkpoint usable for the remaining jobs and causes a nonzero exit after the sequence. To retry without GPUs or retraining, use `bash cmopd/pod/train.sh upload` with the same seed and output path. To retry a single teacher, append `--only teacher_accuracy_gdpo` or `--only teacher_format_gdpo`.

## Repeat student training with fixed specialists

On the original pod, keep both seed-42 step-150 teacher exports in place. Use the same
W&B project and entity as the original study. From the repository root run

```bash
source .venv/bin/activate
python -m cmopd.run --seed 43 --teacher-seed 42
bash cmopd/pod/train.sh students 43 44
```

The first command prints the plan. The second runs the balanced GDPO baseline and
ten distillation variants per student seed, sequentially on all eight GPUs. It
checks the local teacher exports before starting, skips both teacher jobs and
never uploads checkpoints. Only the W&B credential is needed. Student outputs
and W&B groups are separate for each seed. Rerun the same command to resume.
Keep the original seed-42 exports unchanged throughout the study.

For a subset or another teacher seed, use the Python launcher, for example
`python -m cmopd.run --execute --wandb --teacher-seed 42 --seed 43 --only smopd_forward_kl_full_vocab`.
The teacher and student directories share the same output root. Without
`--teacher-seed`, the ordinary study still trains its own specialists.

## Manual launch

For local-only runs, use the following commands. The Python launcher also accepts `--wandb` and `--upload-teachers` on full training runs. The pod scripts enable both automatically for the study.

```bash
uv sync --python 3.12 --frozen --all-packages --extra vllm --extra fsdp --extra test
source .venv/bin/activate
python -m pytest -q cmopd/tests
python -m cmopd.run --prepare
```

The last command verifies the SHA-256 digests of 3,920 training and 80 test examples, fetching missing files from [ToolRL](https://github.com/qiancheng0/ToolRL/tree/8cee13ec0ca72f0461da372a93a6fd8140dbb840/dataset/rlla_4k). No training starts without `--execute`. Use `--verbose` to inspect every Hydra override.

Start with two short updates per selected experiment, including exports and reloads. Use this to check GPU memory, Ray, vLLM sleep/wake, transfer of the GDPO scores, and teacher counts.

```bash
python -m cmopd.run --smoke --execute \
  --only teacher_accuracy_gdpo --only teacher_format_gdpo \
  --only smopd_forward_kl_top16 --only rollout_balanced_forward_kl_full_vocab \
  --only alternating_step_reverse_kl_top16
```

Smoke mode uses eight prompts per update and limits responses to 128 tokens. It writes to a separate tree. For the full 13-run study, use

```bash
python -m cmopd.run --seed 42 --execute
```

Each subprocess must finish successfully and export a Hugging Face checkpoint before the next starts. The first two runs train specialists independently from Qwen/Qwen2.5-1.5B-Instruct. Their final local checkpoints supply every student run, which also begins from the original Qwen model. No external specialist is used. Use repeated `--only` arguments to run a subset in study order. A selected distillation run requires both teachers in the same mode directory at the selected teacher seed.

Outputs are in `checkpoints/cmopd/{study,smoke}/seed_<seed>/<experiment>/`. Each contains the overrides, console-equivalent JSONL metrics, and up to two recent actor checkpoints with model, optimizer, trainer state and HF exports. Allow hundreds of GB for the study. Choose `--output` for a different storage root. Repeating a command skips completed exports, preserves prior metrics and uses verl auto-resume for incomplete jobs. Use a fresh output root for changed settings.

## Experiment definitions

| Name | Accuracy weight | Format weight | Distillation |
|---|---:|---:|---|
| `teacher_accuracy_gdpo` | 0.9 | 0.1 | None |
| `teacher_format_gdpo` | 0.1 | 0.9 | None |
| `baseline_balanced_gdpo` | 0.5 | 0.5 | None |
| All distillation runs, including optional fusion variants | 0.5 | 0.5 | GDPO plus token-mean KL with coefficient 1 |

| Prefix | Teacher assignment | Forward top-16 | Full forward | Student top-16 reverse |
|---|---|---|---|---|
| `smopd` | Both teachers score every rollout | Yes | Yes | Yes |
| `rollout_balanced` | Exact random 50/50 split across each global optimizer batch | Yes | Yes | Yes |
| `random_step` | One uniform draw per update, shared across all ranks | Yes | No | Yes |
| `alternating_step` | Accuracy on the first update, then format, repeating | Yes | No | Yes |

Assignment is deterministic given the seed, update index, rank and row order. It occurs after optimizer minibatch selection and before dynamic microbatch packing. Balance is by rollout count, not response length. For 32 prompts and 8 rollouts, expect 256 teacher rows per specialist for SMOPD, 128 each for rollout-balanced and 256/0 or 0/256 for step schedules. Check the `accuracy_teacher_rows`, `format_teacher_rows`, `cmopd_kl` and `pg_loss` metrics. Test metrics include accuracy reward, format pass rate and their sum on RLLA. Timing and GPU memory are logged by verl. Teacher row counts do not measure wall-clock savings.

The actor runs FSDP on all eight ranks, with vLLM TP=1 for student rollouts. Each rank loads both BF16 teachers locally in evaluation mode with no gradient tracking. No teacher server pool is allocated. Scoring uses causal prefixes, right-padded independent sequences, and only unmasked response predictions. The teacher LM heads and FP32 KL computations run in chunks of 256 token positions, adjustable with `--chunk-size`. Backward recomputes the chunks to save memory. The student still materializes packed logits. If memory is tight, reduce the actor token budget in `run.py` while keeping it at least as large as the maximum sequence length.

## Reproduction choices

The study uses 150 optimizer updates, eight student responses per prompt, learning rate 1e-6, a 1,024 token response limit, and single-pass greedy validation every 25 updates. The paper leaves some RLLA details unspecified. We use 32 prompts per global update (`--batch`), one optimizer minibatch per rollout iteration, one PPO epoch, sampling temperature and top-p 1.0, an 8,192-token prompt limit with overlength filtering, and the pinned verl AdamW settings. Use the same settings across comparisons. The scorer comes from [verl's earlier RLLA implementation](https://github.com/verl-project/verl/blob/4525109047c10e4e8145751a86c4fef3d1f47a0d/verl/utils/reward_score/rlla.py), adapted to decode Qwen independently of run names.

- Full forward KL uses an equal arithmetic mixture of full teacher probabilities for SMOPD.
- Forward top-16 follows [Eq. 6](https://arxiv.org/html/2608.03092v2#S3.SS2). Keep the largest 16 pooled candidates, normalize their masses and combine duplicate IDs after selection. Student probabilities use the full vocabulary denominator. These normalization and duplicate conventions are explicit reproduction choices.
- The original reverse KL takes the student's top 16 IDs, restricts the student and the arithmetic teacher target to those IDs, then renormalizes each. This extends the paper's sampled-token reverse objective.

## Optional SMOPD fusion experiments

The four additional runs keep both teachers on every rollout. They reuse the
seed-42 specialists, preserve the original run names and leave the default
`study` and `students` schedules unchanged.

| Experiment | Teacher scores and support |
|---|---|
| `smopd_forward_kl_top16_combined` | Average full teacher probabilities, take the mixture's top 16, then renormalize. |
| `smopd_logit_fusion_forward_kl_top16_combined` | Average raw logits across the full vocabulary, take the top 16 and apply softmax. |
| `smopd_logit_fusion_forward_kl_top16_pooled` | Take the union of the two top-16 ID lists. Rank each distinct ID by the mean of both logits, keep 16 and apply softmax. |
| `smopd_logit_fusion_reverse_kl_top16` | Use the student's top 16. Average teacher logits on those IDs, then normalize student and teacher separately on that support. |

In the pooled logit variant, both teachers score each candidate even when only
one proposed it. The original `smopd_forward_kl_top16` retains its duplicate
handling and probability pooling. All forward variants use the student's full
softmax denominator. Logit fusion uses the arithmetic mean of raw logits at
temperature one, equivalent to a normalized geometric mean of probabilities.

From the repository root on the original pod, preview the plan and launch
only these four experiments per seed. The pod command uses W&B and runs one
experiment at a time. Pass just `42` to run a single seed.

```bash
source .venv/bin/activate
python -m cmopd.run --fusion --seed 42 --teacher-seed 42
bash cmopd/pod/train.sh fusion 42 43 44
```

Use `python -m cmopd.run --execute --smoke --fusion --teacher-seed 42`
for two updates per variant using existing seed-42 smoke teachers.
To select one variant, replace `--fusion` with `--only EXPERIMENT_NAME`.

The following optional probe compares all seven objectives on the same eight
fixed responses and writes `fusion_gradient_prompt_0.json` separately.

```bash
torchrun --standalone --nproc-per-node=8 -m cmopd.diagnose --fusion --seed 42 --teacher-seed 42 --prompt-index 0
```

On fixed student support, the log of the fused teacher distribution differs
from the mean of the two normalized log distributions by a constant across
tokens. This constant drops out of the reverse KL student gradient. The
equal-weight gradient gap for reverse logit fusion should therefore be near
rounding error. The KL values themselves can differ.

## Full-vocabulary step schedules and routing variance

These two opt-in runs complete the full forward KL comparison. They leave the original
study and fusion lists unchanged. Reuse the original seed-42, step-150 accuracy and
format exports. On a new pod restore both exact Hugging Face revisions under
`checkpoints/cmopd/study/seed_42/teacher_{accuracy,format}_gdpo/global_step_150/actor/huggingface/`.
Set `WANDB_PROJECT` and `WANDB_ENTITY` to your original values.

```bash
source .venv/bin/activate
python -m cmopd.run --full-step --teacher-seed 42 --seed 42
bash cmopd/pod/train.sh full-step 42 43 44
torchrun --standalone --nproc-per-node=8 -m cmopd.diagnose --variance --seed 42 --teacher-seed 42 --prompt-count 32 --wandb
```

The first command after activation prints a plan. The launcher runs
`random_step_forward_kl_full_vocab` and `alternating_step_forward_kl_full_vocab`
sequentially for each seed, with the same balanced GDPO anchor and 150 updates.
For the standalone probe use an authenticated W&B environment or omit `--wandb`.
It needs only the two teachers and base model. Run it before or after student training.

The probe saves `variance_prompt_0_count_32_teachers_42.json` in the student seed directory.
It reports each eight-rollout prompt and the joint 256-rollout batch separately. The joint
calculation balances across the full batch, dividing summed gradients by the total response
token count. With `--wandb` it logs the batch metrics and uploads the complete JSON file.

The variance trace is the expected squared distance from the mean gradient over teacher
assignments. Relative variance divides by the squared simultaneous gradient norm.
Relative MSE adds the relative squared bias. Random-step and balanced moments are exact
for these frozen rollouts. Alternation has zero randomness at a known phase, so compare
its phase errors, phase dispersion and complete cycle average. The probe excludes the
GDPO gradient, clipping, optimizer state and variability from resampling responses.
The [larger study design and audit](SCALING.md) includes the proposed four- and
eight-teacher settings. Only the moment calculations currently support arbitrary teacher counts.

## Fixed-student diagnostic

After training the specialists, run the optional probe separately. Use the same `--output`, `--seed` and `--smoke` settings as the teacher runs.

```bash
torchrun --standalone --nproc-per-node=8 -m cmopd.diagnose --seed 42 --prompt-index 0
```

To vary the probe seed while holding the specialists fixed, use `--seed 43 --teacher-seed 42`.
This changes both generation and assignment randomness. The probe writes
`norm_gradient_prompt_0_teachers_42.json` under `seed_43` for prompt 0.

Each rank generates one response to the same training prompt. The probe freezes the trajectories, measures the gradient of OPD alone with respect to the student's final RMSNorm scale, and never applies an optimizer update. It uses an FP32 student for numerical comparisons and BF16 teachers. It saves `norm_gradient_prompt_<index>.json` alongside the run directories. Repeat with other indices for a broader sample.

For each objective, inspect the relative gap between the mean of both individual gradients and the simultaneous gradient, plus the relative error and cosine similarity of scheduled averages over 1 to 512 draws. For exact forward KL on fixed prefixes, the individual mean and simultaneous gradients agree up to rounding. This identity need not hold after pooled truncation or for reverse KL against an arithmetic mixture. The probe measures one parameter block. It does not establish convergence of changing on-policy training trajectories.
