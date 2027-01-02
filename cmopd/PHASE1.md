# Phase 1 · Frozen 3B gradient experiments A and B

One Linux x86-64 node with **one H200 or two B200s**. Use a CUDA 13 compatible NVIDIA driver, git, Python 3 with pip, bash, flock and a writable home directory. Allow about 100 GB free for model downloads, Python wheels, the environment and temporary gradients. The complete study transfers about 105 GB of weights over time. Only the base, both teachers and the current student need to be on disk together (~25 GB). Only PyTorch, Transformers and the probe dependencies are installed. No training, vLLM, Ray or BFCL setup runs.

## Start on a fresh pod

```bash
cd "$HOME" && git clone --depth 1 --branch master https://github.com/oldpilluwu/c-mopd.git && cd c-mopd && WANDB_ENTITY=fawwazamin29-university-of-dhaka WANDB_PROJECT=c-mopd bash cmopd/pod/two.sh phase1 launch
```

Enter a Hugging Face **read** token with access to the private 3B teachers and students and your W&B API key at the hidden prompts. Alternatively set HF_TOKEN and WANDB_API_KEY as pod secrets. No PB backup password or HF write access is needed. Append `--no-wandb` for local results only. The command prints a background PID. It runs setup, CPU tests, model checks, a GPU smoke test, all 15 checkpoints in sequence and final aggregation. A PID only confirms launch.

```bash
cd "$HOME/c-mopd"
tail -f logs/phase1.log
```

One GPU handles a complete batch at a time. Two GPUs process the two independent generation repeats concurrently for the same checkpoint. Each GPU holds one FP32 student and both BF16 teachers. Jobs have fixed seeds independent of worker number. Floating point differences between hardware types can change generations. Logs include per-prompt elapsed seconds, report completions and the W&B recovery ID. The default study is substantial, with **61,440 generated answers** plus a short smoke test. Each answer needs three gradient evaluations per objective. The seven A+B checkpoints use 14 objectives each, the eight A-only checkpoints use four. Use early full batches to estimate time on your pod.

## Status and recovery

```bash
cd "$HOME/c-mopd"
find checkpoints/phase1/study -maxdepth 1 -name '*-rep*.json.gz' | wc -l
cat checkpoints/phase1/study/completed.json
ls -lh checkpoints/phase1/phase1-results.tar.gz
tail -10 logs/phase1.log
```

Expect **240 reports**, **14,040 unique summary rows**, a final archive and exit code 0 for the complete default study. Download `$HOME/c-mopd/checkpoints/phase1/phase1-results.tar.gz` before releasing the pod. The archive contains the design, per-batch reports, measurements.csv.gz, summary.csv, experiment_a.csv (6,480 rows), experiment_b.csv (10,584 rows) and completion record. The shared rows appear once in summary.csv.

- On the same checkout repeat the launch from inside the repository. Valid local reports are skipped. Each completed prompt group is cached locally until its report is saved. The launcher uses a lock against duplicate runs.
- W&B receives the design, compact reports as each 32-prompt repeat finishes, final tables and completion record. No raw gradients, generated text or model weights are uploaded. Each uploaded report includes response lengths and device metadata. W&B sync is asynchronous.
- On a replacement pod append `--resume-run ENTITY/PROJECT/RUN_ID` to the fresh launch, using the recovery ID from the previous log. Only fully synced, matching report files are reused. The replacement logs to a new run and republishes recovered reports. Interrupted and unsynced work is recomputed. If W&B is disabled, recovery requires local storage.
- Other modes from the checkout are `bash cmopd/pod/two.sh phase1 plan` (Python 3.10+), `smoke` (foreground, no W&B) and `all` (foreground). To limit a pilot, append for example `--students base pb-forward-42 --output checkpoints/phase1-pilot`. Use a separate output for a partial run.

## Experimental design

**A** asks whether balancing the two teachers within each prompt helps across checkpoints. Every row in the table below uses forward and reverse KL with the full vocabulary and with the student's top 16. These are four separate measurements on each checkpoint, independent of how it was trained.

**B** asks how much information is lost when only a few tokens are kept. The base and the six seed-42 distillation checkpoints use both full objectives plus three support rules for each of k = 8, 16, 32 and 64. This covers both training directions for each method with one common seed. The four measurements shared with A use the very same responses, gradients and assignment draws.

| Frozen checkpoint | Seed 42 | Seed 43 | B |
|---|---|---|---|
| Qwen2.5-3B-Instruct | Shared public base | Same base | Yes |
| Balanced GDPO | Private | Private | No |
| SMOPD forward full | Private | Private | 42 |
| SMOPD reverse student-16, averaged logits | Private | Public | 42 |
| MOPD forward full | Private | Private | 42 |
| MOPD reverse student-16 | Private | Public | 42 |
| PB-MOPD forward full | Public | Public | 42 |
| PB-MOPD reverse student-16 | Public | Public | 42 |

The base and two private seed-42 teachers use the [fixed PB sources](pb.py). Both teachers can score every prompt. The four PB-MOPD exports use the [public step-150 snapshots](https://huggingface.co/oldpilluwu/c-mopd-pb-recovery-v1/tree/6faaf5c4095c3eee294b36f97c8f58d1cc3e2e4c/3b/study). The [catalog](phase1.py) explicitly selects logit fusion for reverse SMOPD. The exploratory probability-mixture reverse and combined-teacher-top-16 forward checkpoints are excluded for both seeds.

The launcher checks all requested repositories before the first rollout. Four private seed-42 exports (GDPO, SMOPD forward and both MOPD directions) resolve to specific revisions on first launch. Other revisions are fixed in code. The exact sources, file metadata and objectives are recorded in study/design.json and reused on recovery. Weight hashes, file sizes, model dimensions and token IDs are checked on download. Temporary student copies are released as each checkpoint finishes. The Hub is read-only. If you have an older Phase 1 directory, choose a new output path with `--output checkpoints/phase1-ab`.

The same eight disjoint batches of 32 distinct RLLA training prompts are used for each checkpoint. Selection excludes the previous 32 probe prompts, duplicate prompt text and exact test-set matches. These are fresh probe batches from the training distribution, not a held-out accuracy benchmark. Two independent generations per batch each produce eight samples per prompt at temperature 1, top-p 1, no top-k decoding filter, repetition penalty 1, and at most 1,024 new tokens. EOS counts, padding does not. The smoke run uses two prompts and a cap of 32 tokens in a separate folder.

Each response is scored once per model forward. The code differentiates two teacher losses and an independently constructed simultaneous loss on the same prefixes. This is an offline comparison of one-query estimators, so measuring the reference requires both teachers. The route-independent GDPO term is omitted. The student is frozen except for measuring gradients on the final norm and both norm weights in layers 0, 1, 18, 19, 34 and 35. The four regions are also reported separately for fixed-prompt panels.

| Objective | Simultaneous reference |
|---|---|
| forward_full | Mean of full teacher probabilities |
| reverse_full | Normalized geometric pool over the full vocabulary |
| forward_student_k | Normalize each teacher on the student's fixed IDs, then average. Normalize the student there too. |
| reverse_student_k | Geometric pool on the student's fixed IDs with both sides normalized |
| forward_teacher_k | Independently truncate and normalize each teacher, average on the union, sum duplicate masses, retain full student denominator |

Each k is 8, 16, 32 or 64. Selecting the largest entries of the mixed teacher distribution would require both teachers and would define a different target. Retained masses refer to the original full distributions, using the union for student mass under teacher selection.

## Interpreting results

Use `panel=fixed_prompts, section=all, route=prompt` as the primary comparison. The first 2, 4 and 8 answers are nested subsets of the same prompts. The secondary fixed_64 panel partitions each batch into groups of 32, 16 or 8 prompts respectively. For inference average panels within repeat and repeats within prompt batch first. The summary provides the mean signed variance gap (global minus selected route) and its standard error across the eight prompt batches. Percentage reductions are stored as fractions. Report the signed gap separately from mean fractional reductions.

- `iid` assigns teachers independently. `global` balances the full panel. `random` reshuffles groups at every draw and has the global law in expectation.
- `length` balances consecutive groups sorted by response length. `length_matched_shuffle` shuffles response identities within eight length bands before balancing the resulting pseudo-prompts. `prompt` uses the actual prompt groups.
- `variance` is the exact assignment covariance trace for gradients divided by the shared response-token count. `relative_variance` divides by the squared matched reference norm. `between_share` and `threshold` describe prompt grouping. `measured_mse` uses 128 redraws versus the matched reference.
- `matched_bias_sq` compares the mean routed gradient to the simultaneous target. `truncation_sq` compares that target to full KL of the same direction. `full_mse` adds routing variance to the observed squared mean-to-full error, including numerical discrepancies. Relative bias and truncation are ratios of norms. Zero denominators give missing relative statistics.
- This study measures gradient estimation on frozen teachers and students. It cannot establish benchmark gains or end-to-end speedups.
