# Phase 1 · Frozen 3B gradient experiments

One Linux x86-64 node with **one H200 or two B200s**. Use a CUDA 13 compatible NVIDIA driver, git, Python 3 with pip, bash, flock and a writable home directory. Allow about 100 GB free for the seven model exports (~43 GB), Python wheels, environment and temporary gradients. Only PyTorch, Transformers and the probe dependencies are installed. No training, vLLM, Ray or BFCL setup runs.

## Start on a fresh pod

```bash
cd "$HOME" && git clone --depth 1 --branch master https://github.com/oldpilluwu/c-mopd.git && cd c-mopd && WANDB_ENTITY=fawwazamin29-university-of-dhaka WANDB_PROJECT=c-mopd bash cmopd/pod/two.sh phase1 launch
```

Enter a Hugging Face **read** token with access to the private 3B teachers and your W&B API key at the hidden prompts. Alternatively set HF_TOKEN and WANDB_API_KEY as pod secrets. No PB backup password or HF write access is needed. Append `--no-wandb` for local results only. The command prints a background PID. It runs setup, CPU tests, model checks, a GPU smoke test, all five checkpoints in sequence and final aggregation. A PID only confirms launch.

```bash
cd "$HOME/c-mopd"
tail -f logs/phase1.log
```

One GPU handles a complete batch at a time. Two GPUs process the two independent generation repeats concurrently for the same checkpoint. Each GPU holds one FP32 student and both BF16 teachers. Jobs have fixed seeds independent of worker number. Floating point differences between hardware types can change generations. Logs include per-prompt elapsed seconds, report completions and the W&B recovery ID. The default study is substantial, with **20,480 generated answers** and three gradient evaluations for each of 14 losses per answer. Use early full batches to estimate time on your pod.

## Status and recovery

```bash
cd "$HOME/c-mopd"
find checkpoints/phase1/study -maxdepth 1 -name '*-rep*.json.gz' | wc -l
cat checkpoints/phase1/study/completed.json
ls -lh checkpoints/phase1/phase1-results.tar.gz
tail -10 logs/phase1.log
```

Expect **80 reports**, **7,560 summary rows**, a final archive and exit code 0 for the complete default study. Download `$HOME/c-mopd/checkpoints/phase1/phase1-results.tar.gz` before releasing the pod. The archive contains the design, per-batch reports, measurements.csv.gz, summary.csv and completion record.

- On the same checkout repeat the launch from inside the repository. Valid local reports are skipped. Each completed prompt group is cached locally until its report is saved. The launcher uses a lock against duplicate runs.
- W&B receives the design, compact reports as each 32-prompt repeat finishes, final tables and completion record. No raw gradients, generated text or model weights are uploaded. Each uploaded report includes response lengths and device metadata. W&B sync is asynchronous.
- On a replacement pod append `--resume-run ENTITY/PROJECT/RUN_ID` to the fresh launch, using the recovery ID from the previous log. Only fully synced, matching report files are reused. The replacement logs to a new run and republishes recovered reports. Interrupted and unsynced work is recomputed. If W&B is disabled, recovery requires local storage.
- Other modes from the checkout are `bash cmopd/pod/two.sh phase1 plan` (Python 3.10+), `smoke` (foreground, no W&B) and `all` (foreground). To limit a pilot, append for example `--students base pb-forward-42 --output checkpoints/phase1-pilot`. Use a separate output for a partial run.

## Experimental design

The base and both seed-42 teachers use the pinned [PB sources](pb.py). The four final students are the forward-full and reverse-student-16 PB-MOPD checkpoints at step 150 for seeds 42 and 43. Each student is fetched just before use from the [pinned public export](https://huggingface.co/oldpilluwu/c-mopd-pb-recovery-v1/tree/6faaf5c4095c3eee294b36f97c8f58d1cc3e2e4c/3b/study). Downloads are restricted to the matching model assets and checked against Hub metadata, model dimensions and vocabulary. The teacher pair is fixed across student seeds.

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
