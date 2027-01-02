# Phase 2 · PB-MOPD versus SMOPD on two B200s

This study trains two 3B students with forward KL on the student's top 32 tokens. It profiles both training jobs and evaluates both students plus their existing full-vocabulary counterparts. The comparisons use seed 42 throughout.

## Start on a fresh pod

Use one Linux x86-64 pod with two visible B200s, a CUDA 13 compatible driver, sufficient shared memory for Ray, git, bash, Python 3 and pip or uv. Allow roughly 180 GB of writable space for the training stack, download caches and models. This is a planning estimate. Use a persistent volume for the checkout if the pod may be reclaimed.

```bash
cd "$HOME" && git clone --depth 1 --branch master https://github.com/oldpilluwu/c-mopd.git && cd c-mopd && WANDB_ENTITY=fawwazamin29-university-of-dhaka WANDB_PROJECT=c-mopd bash cmopd/pod/two.sh phase2 launch
```

Enter a Hugging Face read token with access to the two private teachers and the private SMOPD forward checkpoint, then the W&B API key. You can also set HF_TOKEN and WANDB_API_KEY as pod secrets. The launcher runs in the background. Follow progress with `tail -f "$HOME/c-mopd/logs/phase2.log"`.

- `bash cmopd/pod/two.sh phase2 plan` prints the schedule without credentials or CUDA.
- `smoke` runs the two short checks in the foreground without W&B. The main launcher already includes these.
- `all` runs everything in the foreground. Append `--no-wandb` to launch or all for local logging only.
- On the same checkout, repeat the command beginning with `WANDB_ENTITY=` to skip completed training runs and benchmark evaluations. Keep the same settings. An interrupted training run restarts from the base. No optimizer state is saved. W&B receives metrics and reports. Both new student exports stay on the pod. A lost ephemeral volume requires a fresh run.

## Run order

1. Install the locked environment and isolated BFCL scorer, run CPU tests, verify the dataset and restore the pinned models. The [base and two teachers](pb.py) and [full-vocabulary references](phase1.py) match the completed Phase 1 study. Hugging Face access is read-only.
2. Run a two-update training, profiling and benchmark smoke check for each method in a separate directory.
3. Train SMOPD top-32 for 150 updates. Check the per-rank profiles. Evaluate the final student on RLLA, API-Bank and BFCL v4.
4. Repeat step 3 for PB-MOPD top-32. Each student starts from Qwen2.5-3B-Instruct with the same learning rate, anchor, on-policy generation settings and frozen accuracy and format teachers. No replay or gradient probe runs inside the timed jobs.
5. Evaluate the two existing full-vocabulary students with the same scorer and decoding settings. Each benchmark runs sequentially on one visible device. Both GPUs participate in training.
6. Save the two training profiles, 12 benchmark evaluations and paired comparisons. W&B uses group `phase2-3b-forward-top32-seed-42` and the final summary run is `phase2-3b-efficiency`.

## What is measured

Each update uses 32 prompts and eight generated responses per prompt. At each valid response position, the student selects its top 32 token IDs using the same nested selection as Phase 1. The student and each queried teacher are normalized separately on those IDs. SMOPD takes the arithmetic mean of the two restricted teacher distributions. PB-MOPD randomly assigns four responses per prompt to each teacher. Both use the same response-token denominator and reward-based training anchor. During training, the number of teacher-sequence assignments per update is 512 for SMOPD and 256 for PB-MOPD. Both models still compute full output projections before gathering the selected tokens.

**Efficiency** is measured only on the two new training runs. A fixed seed and common recipe control the starting conditions. Each policy generates its own responses as training progresses, so generated lengths and padding can differ. Use both the raw and normalized results.

- `efficiency.csv` reports SMOPD, PB-MOPD, the signed difference and percentage reduction relative to SMOPD. Positive reductions mean less time, memory or work. Report actual training time separately from teacher-side savings.
- `training_wall_s` covers the trainer subprocess including Ray startup, generation, training, final validation and export. It excludes installation, model downloads, smoke tests and downstream evaluation. The steady means use updates 6–149.
- `teacher_gpu_s` sums CUDA event durations across both ranks for encoder calls including padding and gathering, and teacher output projections including backward recomputation. Parallel GPU times add up. This is a stream-time measurement, separate from elapsed wall time. Per-million rates use the actual unpadded input or response token counts before counting teacher multiplicity.
- `teacher_tokens` counts unpadded prompt and response tokens submitted to teacher encoders. `padded_teacher_tokens` counts their padded shapes. `supervised_tokens` counts valid response positions per teacher. `head_tokens` also includes repeated projections during backward.
- `actor_peak_gib` and `actor_reserved_gib` are maximum per-device PyTorch memory during an actor update, including both teachers and the student. `teacher_weight_gib` measures teacher parameter storage. `max_teacher_logits_gib` is the largest combined teacher output tensor size for one chunk. Neither isolates all temporary teacher allocations. Both teachers stay resident for both methods.
- `comparison.csv` contains greedy, avg@8 and pass@8 scores. `paired.json` gives prompt-paired bootstrap intervals for PB-MOPD minus SMOPD at each support and top-32 minus full vocabulary within each method. Intervals describe benchmark prompt variation, with a single training seed. BFCL's weighted aggregate stays separate from prompt-level comparisons.

## Verify completion

```bash
cd "$HOME/c-mopd"
ROOT=checkpoints/phase2/3b/study/seed_42
cat "$ROOT/completed.json"
cat "$ROOT/efficiency.csv"
ls -lh checkpoints/phase2-results.tar.gz
tail -n 10 logs/phase2.log
```

Expect two 150-step runs, 12 evaluations, a results archive and exit code 0. Download `checkpoints/phase2-results.tar.gz` before releasing the pod. This contains the profiles, scores, raw evaluation outputs and provenance. Keep the archive local if the generated text is sensitive. To retain student weights, also save the two directories matching `$ROOT/*_forward_kl_student_top32/global_step_150/actor/huggingface`.
