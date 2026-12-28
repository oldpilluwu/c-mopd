# Complete the two-teacher comparison

Run from the existing pod in tmux. Allow about 300 GB of additional free space for weights, downloads, smoke runs, probes and evaluations. Keep the original checkpoint and benchmark directories for comparisons.

```bash
cd /workspace/c-mopd && git pull --ff-only && mkdir -p logs && (
  set -o pipefail
  export WANDB_ENTITY=fawwazamin29-university-of-dhaka
  bash cmopd/pod/two.sh extend all 2>&1 | tee -a logs/extension.log
)
```

If unset, the launcher prompts for `HF_TOKEN` with read access to the private teachers and `WANDB_API_KEY`. Enter them only at the hidden prompts. The default project is `c-mopd`. Two visible GPUs use `NCCL_NVLS_ENABLE=0` by default. Four and eight GPUs are also supported. Run `bash cmopd/pod/two.sh extend plan` to list the jobs without training.

## Inputs

Both sizes use their original accuracy and format specialists from seed 42. The launcher downloads and verifies both teacher pairs before starting either smoke test. It uses the existing benchmark sources and 3B upload receipts when present. Otherwise, the default repositories under `CMOPD_HF_OWNER` (default `oldpilluwu`) are:

- `c-mopd-3b-teacher-accuracy-seed-42` and `c-mopd-3b-teacher-format-seed-42`
- `c-mopd-teacher-accuracy-seed-42` and `c-mopd-teacher-format-seed-42`

For custom names set `CMOPD_3B_ACCURACY_REPO`, `CMOPD_3B_FORMAT_REPO`, `CMOPD_ACCURACY_REPO` and `CMOPD_FORMAT_REPO` to full repository IDs. Replace `_REPO` with `_REVISION` to pin a commit manually. Resumes verify the recorded revisions.

If the 3B teachers are still only on this pod, use `extend all --local-3b` to read their original step-150 exports from `checkpoints/two-teacher-3b/study/seed_42`. The smaller teachers still come from the Hub. Keep this choice unchanged on restart.

## Schedule

The two smoke jobs each run two logit-fusion updates, gradient checks and small evaluations without W&B logging. After both pass, the following groups run in order.

| Size | Student seed | Jobs |
| --- | --- | --- |
| 3B | 42 | SMOPD reverse KL with mean teacher logits |
| 3B | 43 | Balanced GDPO, both full forward KL methods, SMOPD forward mixed top 16 and all three reverse KL methods |
| 1.5B | 42 | SMOPD reverse probability mean, rollout-balanced MOPD reverse and SMOPD reverse logit mean |

All three reverse losses use the student's top 16 tokens at each position. The new SMOPD target averages both teachers' raw logits equally on those IDs. Student and target are normalized separately over the same 16 tokens. The KL term uses the existing global response-token mean and balanced GDPO anchor. The forward top-16 control still selects tokens from the probability mixture.

Each student starts from its base model for 150 updates of 32 prompts × 8 responses. Training seeds govern data order, rollout sampling and routing. Probe and evaluation sampling seeds stay fixed. Each group measures a base probe and each distilled student has probes at steps 50, 100 and 150. Both full forward methods and all three reverse methods replay complementary routes at pre-update steps 0, 50 and 100. Evaluations run one model per GPU after each training group.

## Outputs and restart

Check progress with `tail -f logs/extension.log`. Rerun the same command to skip completed work. The weights-only setting restarts an interrupted training job at step zero. Keep the GPU count, paths and W&B setting unchanged. All new files go under `checkpoints/extension`, with separate size, smoke/study and seed directories.

```bash
D=checkpoints/extension
find "$D"/*/study -name completed | wc -l        # 11
find "$D"/*/study -name report.json | wc -l      # 33
find "$D"/*/study -name comparison.json | wc -l  # 27
find "$D"/*/study -name metrics.json | wc -l     # 33
ls -lh checkpoints/extension-results.tar.gz
```

Download `checkpoints/extension-results.tar.gz` for the new training logs, summaries, probe and replay reports, saved answers and comparison tables. Keep the separate original archives. Model weights, raw tensor dumps and W&B state stay out of this archive.

The root CSV tables use fractions. Multiply differences by 100 for percentage points. They include greedy, avg@8 and pass@8 for RLLA joint, category-weighted BFCL v4 AST, API-Bank exact and single exact. Each group's comparison.csv also contains detailed diagnostics. The root paired.csv uses BFCL category weights, whereas the per-group paired.json lists prompt-level and per-category results.

- `scores.csv` lists individual results.
- `paired.csv` gives signed and absolute differences within each size and seed.
- `seeds_3b.csv` gives both seeds, means and sample standard deviations for methods and differences.
- `scaling.csv` compares seed-42 differences across sizes. Confidence intervals cover paired prompt resampling across 2,000 draws and exclude training-seed variation.

Prior scores are read from `two-teacher-3b/study/seed_42`, `benchmarks/study/both` and `two-teacher/study/seed_42` under the checkpoint parent. Missing earlier comparisons are logged and omitted. The original 1.5B RLLA results may be on a different pod. The 11 new jobs work independently of those scores.

To back up just the 11 new final students to private Hugging Face repositories, use a write token with the separate command below. It checks remote sizes and records receipts. Training never automatically uploads weights.

```bash
unset HF_TOKEN
bash cmopd/pod/two.sh extend upload
```
