# Phase 1 · Frozen 3B gradient experiments A and B

One Linux x86-64 node with **one H200 or two B200s**. Use a CUDA 13 compatible NVIDIA driver, git, Python 3 with pip, bash, flock and a writable home directory. Allow about 100 GB free for model downloads, Python wheels, the environment and temporary gradients. The default study transfers about 43 GB of weights over time. Only the base, both teachers and the current student need to be on disk together (~25 GB). Only PyTorch, Transformers and the probe dependencies are installed. No training, vLLM, Ray or BFCL setup runs.

## Start on a fresh pod

```bash
cd "$HOME" && git clone --depth 1 --branch master https://github.com/oldpilluwu/c-mopd.git && cd c-mopd && WANDB_ENTITY=fawwazamin29-university-of-dhaka WANDB_PROJECT=c-mopd bash cmopd/pod/two.sh phase1 launch
```

Enter a Hugging Face **read** token with access to the private 3B teachers and students and your W&B API key at the hidden prompts. Alternatively set HF_TOKEN and WANDB_API_KEY as pod secrets. No PB backup password or HF write access is needed. Append `--no-wandb` for local results only. The command prints a background PID. It runs setup, CPU tests, model checks, a GPU smoke test, all four student checkpoints in sequence and final aggregation. A PID only confirms launch.

```bash
cd "$HOME/c-mopd"
tail -f logs/phase1.log
```

One GPU handles a complete batch at a time. Two GPUs process different prompt batches concurrently for the same checkpoint. Each GPU holds one FP32 student and both BF16 teachers. Jobs have fixed seeds independent of worker number. Floating point differences between hardware types can change generations. Logs include per-prompt elapsed seconds, report completions and the W&B recovery ID. The default study generates **8,192 answers** and takes **135,168 gradient backward passes**, plus a short smoke test. Each forward-trained checkpoint uses seven forward objectives. Each reverse-trained checkpoint uses four reverse objectives. Estimate the run time from full batches of both types.

## Status and recovery

```bash
cd "$HOME/c-mopd"
find checkpoints/phase1/study -maxdepth 1 -name '*-rep*.json.gz' | wc -l
cat checkpoints/phase1/study/completed.json
ls -lh checkpoints/phase1/phase1-results.tar.gz
tail -10 logs/phase1.log
```

Expect **32 reports**, **2,376 unique summary rows**, a final archive and exit code 0 for the complete default study. Download `$HOME/c-mopd/checkpoints/phase1/phase1-results.tar.gz` before releasing the pod. The archive contains the design, per-batch reports, measurements.csv.gz, summary.csv, experiment_a.csv (864 rows), experiment_b.csv (396 rows), pb_vs_smopd.csv (22 rows) and completion record. The shared rows appear once in summary.csv.

- On the same checkout repeat the launch from inside the repository. Valid local reports are skipped. Each completed prompt group is cached locally until its report is saved. The launcher uses a lock against duplicate runs.
- W&B receives the design, compact reports as each 32-prompt batch finishes, final tables and completion record. No raw gradients, generated text or model weights are uploaded. Each uploaded report includes response lengths and device metadata. W&B sync is asynchronous.
- On a replacement pod append `--resume-run ENTITY/PROJECT/RUN_ID` to the fresh launch, using the recovery ID from the previous log. Only fully synced, matching report files are reused. The replacement logs to a new run and republishes recovered reports. Interrupted and unsynced work is recomputed. If W&B is disabled, recovery requires local storage.
- Other modes from the checkout are `bash cmopd/pod/two.sh phase1 plan` (Python 3.10+), `smoke` (foreground, no W&B) and `all` (foreground). To limit a pilot, append for example `--students smopd-forward-42 pb-forward-42 --output checkpoints/phase1-pilot`. Use a separate output for a partial run.

## Experimental design

The main comparison is **PB-MOPD versus SMOPD**, using two matched pairs of seed-42 students. GDPO remains a reward-based baseline in the separate benchmark study. Global rollout balancing is a routing control calculated from the same gradients, so there is no separate MOPD student in this study. The base provides the shared tokenizer and the smoke test.

| Training objective | SMOPD | PB-MOPD | KL probes on each student |
|---|---|---|---|
| Forward full | smopd-forward-42 | pb-forward-42 | Forward full, student and teacher top-k |
| Reverse student top-16 | smopd-reverse-42 | pb-reverse-42 | Reverse full and student top-k |

The reverse SMOPD checkpoint uses averaged teacher logits. Both PB students come from [public step-150 snapshots](https://huggingface.co/oldpilluwu/c-mopd-pb-recovery-v1/tree/6faaf5c4095c3eee294b36f97c8f58d1cc3e2e4c/3b/study). The two SMOPD students and the [two teachers](pb.py) are private. Both teachers can score every prompt.

**A** measures how closely prompt-balanced gradients match simultaneous SMOPD and how much routing variance changes compared with global balance. Use experiment_a.csv for full KL and student top-16 with all routing controls, in the training direction of each checkpoint.

**B** compares gradient error from truncation and routing at k = 16, 32 and 64, with full vocabulary as the reference. Experiment B reuses all of A's responses and gradients. Use experiment_b.csv for the prompt-balanced estimates across all panels and layers. The full summary.csv also includes the remaining routing controls.

Start with **pb_vs_smopd.csv**. Each row uses eight responses per prompt, all measured layer norms and a single frozen checkpoint. The two gradient estimators use exactly the same prefixes, masks and support rule on that checkpoint. Different checkpoints generate their own responses on the same prompt set.

- `smopd_mse_to_full` measures squared error of the simultaneous gradient relative to simultaneous full KL in the same direction. This is zero at full vocabulary.
- `pb_mse_to_full` measures expected squared error of PB-MOPD against that same full reference. `pb_minus_smopd_mse` is the paired difference, with `gap_se` across the eight prompt batches.
- `pb_mse_to_matched_smopd` measures expected squared error against simultaneous SMOPD with the same support rule. It is the sum of routing variance and squared bias. These errors describe gradient estimates at fixed weights. They do not measure benchmark accuracy or compare raw gradients between different checkpoints.

The launcher checks access to all requested repositories before the first rollout. The private seed-42 forward SMOPD revision is fixed on first launch. Other revisions are pinned in code. The exact sources, file metadata and per-checkpoint objectives are recorded in study/design.json and reused on recovery. Weight hashes, file sizes, model dimensions and token IDs are checked on download. Temporary student copies are released as each checkpoint finishes. The Hub is read-only.

The optional `--exhaustive` setting now adds seed 43 and a second sampling repeat for these same two methods only. Earlier designs have incompatible reports. Use a separate output path such as `--output checkpoints/phase1-paired` if an older study is present.

The same eight disjoint batches of 32 distinct RLLA training prompts are used for each checkpoint. Selection excludes the previous 32 probe prompts, duplicate prompt text and exact test-set matches. These are fresh probe batches from the training distribution, not a held-out accuracy benchmark. Each checkpoint generates one group of eight samples per prompt at temperature 1, top-p 1, no top-k decoding filter, repetition penalty 1, and at most 1,024 new tokens. EOS counts, padding does not. The smoke run uses two prompts and a cap of 32 tokens in a separate folder.

Each response is scored once per model forward. The code differentiates two teacher losses and an independently constructed simultaneous loss on the same prefixes. This is an offline comparison of one-query estimators, so measuring the reference requires both teachers. The route-independent GDPO term is omitted. The student is frozen except for measuring gradients on the final norm and both norm weights in layers 0, 1, 18, 19, 34 and 35. The four regions are also reported separately for fixed-prompt panels.

| Objective | Simultaneous reference |
|---|---|
| forward_full | Mean of full teacher probabilities |
| reverse_full | Normalized geometric pool over the full vocabulary |
| forward_student_k | Normalize each teacher on the student's fixed IDs, then average. Normalize the student there too. |
| reverse_student_k | Geometric pool on the student's fixed IDs with both sides normalized |
| forward_teacher_k | Independently truncate and normalize each teacher, average on the union, sum duplicate masses, retain full student denominator |

Each k is 16, 32 or 64. The eight responses per prompt are independent of token selection. Selecting the largest entries of the mixed teacher distribution would require both teachers and would define a different target. Retained masses refer to the original full distributions, using the union for student mass under teacher selection.

## Interpreting results

Use `panel=fixed_prompts, section=all, route=prompt` as the primary comparison. The first 2, 4 and 8 answers are nested subsets of the same prompts. The secondary fixed_64 panel partitions each batch into groups of 32, 16 or 8 prompts respectively. For inference, average panels and any repeats within prompt batch first. The summary provides the mean signed variance gap (global minus selected route) and its standard error across the eight prompt batches. Percentage reductions are stored as fractions. Report the signed gap separately from mean fractional reductions.

- `iid` assigns teachers independently. `global` balances the full panel. `random` reshuffles groups at every draw and has the global law in expectation.
- `length` balances consecutive groups sorted by response length. `length_matched_shuffle` shuffles response identities within eight length bands before balancing the resulting pseudo-prompts. `prompt` uses the actual prompt groups.
- `variance` is the exact assignment covariance trace for gradients divided by the shared response-token count. `relative_variance` divides by the squared matched reference norm. `between_share` and `threshold` describe prompt grouping. `measured_mse` uses 128 redraws versus the matched reference.
- `matched_bias_sq` compares the mean routed gradient to the simultaneous target. `truncation_sq` compares that target to full KL of the same direction. `full_mse` adds routing variance to the observed squared mean-to-full error, including numerical discrepancies. Relative bias and truncation are ratios of norms. Zero denominators give missing relative statistics.
- This study measures gradient estimation on frozen teachers and students. It cannot establish benchmark gains or end-to-end speedups.
