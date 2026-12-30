# PB-MOPD on two H200s

This study reuses the four seed-42 accuracy and format teachers from Hugging Face. Both students start from their respective Qwen2.5-Instruct base. The exact six Hub revisions are pinned in [pb.py](pb.py) from the previous extension manifests. The launcher verifies file sizes, available weight hashes, architecture and vocabulary. Both modes reuse existing teachers. Only the spot mode below uploads student weights.

## Spot pods with public Hugging Face recovery

Use two H200s with the prerequisites below. Run this on each fresh instance, including after a spot interruption. The checkout lives in your home directory so it does not require write access to /workspace. Choose a writable location with enough temporary space for setup, teachers, and one student.

```bash
cd "$HOME" && git clone --depth 1 --branch master https://github.com/oldpilluwu/c-mopd.git && cd c-mopd && WANDB_ENTITY=fawwazamin29-university-of-dhaka WANDB_PROJECT=c-mopd bash cmopd/pod/two.sh pb spot
```

The launcher prompts privately for the following values unless already provided as pod secrets.

- `PB_BACKUP_PASSWORD` is an independent, strong password of at least 16 characters. Save it in your password manager **before** the first launch. Use exactly the same password on every pod. Losing it prevents automatic recovery and decryption.
- `HF_TOKEN` needs read access to the teachers and permission to create and write a public model repo as oldpilluwu.
- `WANDB_API_KEY` is used for the new `pb-spot-<size>-study-seed-<seed>` groups. Keep the same team and project on every launch.

Follow `tail -f "$HOME/c-mopd/logs/pb.log"`. On an existing checkout rerun just the command starting with `WANDB_ENTITY=` from the repo. Use only one active pod at a time. The launcher installs the pinned environment, runs the CPU tests, and goes straight to the study, skipping the two separate GPU smoke runs. No persistent volume is required. The local spot directory is `checkpoints/pb-spot`.

### What gets saved

The public model repository [oldpilluwu/c-mopd-pb-recovery-v1](https://huggingface.co/oldpilluwu/c-mopd-pb-recovery-v1) is created on first launch. The signed index `pb-index.json` tracks committed files. Each student finishes its full pipeline before the next starts.

1. Train for 150 updates. The launcher watches for live AdamW comparisons at 0, 50, and 100 and uploads each as it appears. AdamW state stays in memory. Only student weights are checkpointed locally.
2. Measure gradients at 50 and 100. Each probe is committed immediately. A base probe is also saved once per size and seed.
3. Publish the final student under `<size>/study/seed_<seed>/<method>/global_step_150/actor/huggingface/`. This commit marks training as recoverable. Intermediate models and optimizer files never go to the Hub.
4. Measure and commit the final gradient probe, then run and commit RLLA, BFCL v4, and API-Bank individually. Publish W&B metrics for this student, verify remote files, save a completion receipt and remove the temporary local student checkpoints. Each pair also gets a comparison and paired scores.
5. At completion the public repository contains eight final models, 28 probe reports, 24 live comparisons, 24 benchmark summaries and the three CSV files described below. Existing teachers, earlier W&B runs and unrelated Hub repositories are untouched.

Final weights, aggregate results, study design and analysis reports are public. Raw tensors, training logs, settings and per-example benchmark files are encrypted before upload. Never reuse either API key as the password. The repo stores no environment dumps, private teacher weights or W&B directories. To recover analysis files on a machine with Python 3.12, huggingface-hub and cryptography installed, run `python -m cmopd.spot_store ./pb-analysis` from this checkout. Add `--models` to include final weights.

### What happens after interruption

- Before the final model commit, the affected student restarts from step zero on a new pod. Its previous attempt's probes and replays are replaced to match the new training run. Earlier completed students stay complete.
- After that commit, the new pod downloads the final student and runs only missing probes and benchmarks. Finished students only need small reports and paired scoring data. A lost connection during an upload leaves the last successful commit available.
- Recovery uses the Hub index. An earlier W&B-only training run does not count as a saved student. A fresh attempt may have a separate W&B training ID.
- Completion prints `Completed all 8 PB-MOPD runs`. The local-only archive commands below apply to the original mode.

## Local-only launch on a fresh pod

Use a Linux x86-64 pod with two visible H200s, a CUDA 13 capable host driver, Git, Bash, Python 3.11 and pip or uv. The [pod prerequisites](TWO_TEACHER.md#start-from-an-empty-workspace) explain the locked environment. Plan for about 350 GB free on a persistent volume, including software, caches, exported weights and tensor archives. This is an estimate. Keep the volume accessible after the compute instance ends.

Run the following command from a terminal. It prompts privately for a read token with access to all four teachers and a W&B API key unless the pod already supplies `HF_TOKEN` and `WANDB_API_KEY`. Set `WANDB_ENTITY` to your team if it differs from the one below.

```bash
cd /workspace && git clone --depth 1 --branch master https://github.com/oldpilluwu/c-mopd.git && cd c-mopd && WANDB_ENTITY=fawwazamin29-university-of-dhaka WANDB_PROJECT=c-mopd bash cmopd/pod/two.sh pb launch
```

The command prints a background PID. Follow setup and training with `tail -f /workspace/c-mopd/logs/pb.log`. Closing the terminal normally leaves the launcher running. A pod shutdown stops it. The launcher installs the locked training and BFCL environments, runs CPU tests, downloads both teacher pairs and bases, and verifies ToolRL data. Two independent two-update smoke checks run first, 1.5B forward and 3B reverse. Smoke results live under separate directories and are never sent to W&B.

For foreground execution use `bash cmopd/pod/two.sh pb all` from the repo. Use `pb plan` for a preview or `pb smoke` for the two checks only. Add `--no-wandb` consistently if needed. The default project is `c-mopd`. Set `--output /path/to/checkpoints` for a different persistent output root.

## Training order

Each row runs forward KL over the full vocabulary, then reverse KL on the student's top 16 tokens. Each student finishes training, probes and evaluation before the next one starts. The study uses both GPUs for training and probes and one GPU for each sequential evaluation.

| Size | Student seed | W&B group |
| --- | --- | --- |
| 1.5B | 42 | pb-1.5b-study-seed-42 |
| 1.5B | 43 | pb-1.5b-study-seed-43 |
| 3B | 42 | pb-3b-study-seed-42 |
| 3B | 43 | pb-3b-study-seed-43 |

Each of 150 updates samples 32 prompts and eight responses per prompt. The trainer groups by prompt UID and shuffles four accuracy and four format assignments within each group. The tags follow each response through GPU dispatch and packing. Incomplete groups fail the run. Each response is scored by one teacher for training. The GDPO anchor, KL coefficient and global token denominator match the previous extension.

At pre-update steps 0, 50 and 100, the optimizer replay evaluates the simultaneous reference, the original globally balanced assignment and its complement, and the prompt-balanced assignment and its complement on the same batch. The simultaneous target uses the probability mean for forward KL or the mean logits for reverse KL, renormalized on student-selected IDs. Replays do not update the optimizer. Exclude replay steps from ordinary training throughput comparisons.

Frozen probes run once per base and size/seed group, and at steps 50, 100 and 150 for each student. Probe sampling stays fixed across training seeds. RLLA, BFCL v4 single-turn and API-Bank use the existing greedy, Avg@8 and Pass@8 scoring protocols. [Benchmark details](BENCHMARKS.md)

## Progress, recovery and downloads

```bash
cd /workspace/c-mopd
find checkpoints/pb/*/study -name completed | wc -l        # 8
find checkpoints/pb/*/study -name report.json | wc -l     # 28
find checkpoints/pb/*/study -name comparison.json | wc -l # 24
find checkpoints/pb/*/study -name metrics.json | wc -l    # 24
tail -n 15 logs/pb.log
(cd checkpoints && sha256sum -c pb-*-tensors.tar.sha256)
```

After a failure, run the same launcher inside the checkout with the same settings. Verified completed training jobs and existing probes and evaluations are skipped. Interrupted training restarts that student at step zero because the checkpoints contain Hugging Face weights only.

After each pair of students finishes, copy the files below off the pod. The compact archive is updated after each group, so download its latest version again at completion. Verify the final log says `Completed all 8 PB-MOPD runs`.

- `checkpoints/pb-results.tar.gz` includes metrics, per-item evaluations, source manifests, probe reports, replay comparisons and the three summary CSV files. Scores and variance reductions are fractions. The paired reports compare reverse minus forward within a size and seed. Use BFCL combined for the category-weighted score.
- `checkpoints/pb-<size>-seed-<seed>-tensors.tar` and its `.sha256` contain 26 raw tensor files per group. These include replay inputs. Keep them private.
- `checkpoints/pb/<size>/study/seed_<seed>/<method>/global_step_150/actor/huggingface/` holds the final student. Save each of these eight directories separately if you need the weights. They are excluded from both archive types.

In `pb/variance.csv`, the reduction is one minus prompt-balanced variance divided by globally balanced variance. In `pb/replays.csv`, single and complement describe separate routed updates. Pair describes the average of those two updates against the simultaneous reference. These measurements do not replace end-to-end baseline runs. There is no new GDPO, simultaneous or rollout-balanced training in this launcher.
