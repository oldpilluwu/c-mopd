# Two teachers on a fresh pod

Use this guide for the five seed-42 jobs. The older `train.sh` workflow trains new specialists.

## Start from an empty workspace

Use one Linux x86-64 node with **four or eight visible GPUs**. The target is four H200s and a host driver compatible with CUDA 13. Choose an image with Bash, NVIDIA access, Python 3 and pip or uv. Allow internet access for package wheels, Hugging Face and the ToolRL data on GitHub. Use a large shared memory allocation for Ray. I would reserve **at least 650 GB free** on persistent storage for software, caches, the smoke test and 15 full checkpoints. This is a planning estimate. Confirm available space after the smoke run.

The launcher counts visible GPUs automatically. With four H200s, each training update still uses 256 responses across the node. Each GPU handles 64 responses through dynamic microbatches. Gradient probes draw two responses per prompt per GPU. Evaluation runs up to four models at once and queues the rest. Keep the same GPU count when resuming a training checkpoint.

The YottaLabs PyTorch 2.9 / Python 3.11 / CUDA 12.8 image can supply the OS and basic tools. First run `nvidia-smi` and check the host driver. The locked project uses Python 3.12, PyTorch 2.14.0+cu130 and vLLM 0.34.0 in its own virtual environment. Use a [CUDA 13 compatible host driver](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) from the 580 series or newer. Prefer a CUDA 13 development image if available to avoid conflicts with the system CUDA compiler. A different container alone cannot upgrade the host driver.

Set `HF_TOKEN` as a pod secret with **read** access to both private repositories. Set `WANDB_API_KEY` for the project `c-mopd`. The script also accepts hidden interactive input. Use `--no-wandb` consistently to keep metrics local. You can set `WANDB_ENTITY` and `WANDB_PROJECT` if needed. Keep tokens out of command lines and source files.

Clone the repository onto the persistent volume using Git. If the repository is private, authenticate with GitHub first. Run these commands in a persistent terminal such as tmux.

```bash
cd /workspace
git clone --depth 1 --branch master https://github.com/oldpilluwu/c-mopd.git
cd c-mopd
bash cmopd/pod/two.sh all
```

The command installs the locked Python 3.12 training environment, runs the CPU tests, checks the GPUs, verifies the RLLA data hashes and installs BFCL in a separate environment. The first run downloads and pins three model revisions in `checkpoints/two-teacher/models/sources.json`.

| Role | Default Hub repository |
|---|---|
| Student initialization | Qwen/Qwen2.5-1.5B-Instruct |
| Tool accuracy teacher | oldpilluwu/c-mopd-teacher-accuracy-seed-42 |
| Format teacher | oldpilluwu/c-mopd-teacher-format-seed-42 |

The downloader checks file sizes, available LFS hashes, model configuration and token IDs. The base tokenizer and chat template are used for all models. Set `CMOPD_ACCURACY_REPO` or `CMOPD_FORMAT_REPO` before the first run to change the sources. Set `CMOPD_BASE_REVISION`, `CMOPD_ACCURACY_REVISION` or `CMOPD_FORMAT_REVISION` to select a specific commit. The original training seed and step are inferred from the project's export convention. Check the recorded commits against any upload receipts you have.

## Run in stages

Use the same launcher with one of these arguments. Running `all` automatically runs `smoke` first and reuses completed work. To inspect the teachers before a long run, run `smoke`, then `preflight`, then `all`.

| Mode | Work |
|---|---|
| `plan` | Print the five jobs without installing software or using credentials. Requires Python 3.10 or newer. |
| `restore` | Set up the pod, fetch the data and verify the three model exports. |
| `smoke` | Two updates per job with eight prompts, 128-token responses, a short probe, replay on the full-forward jobs and six evaluation prompts per model. Results are isolated. |
| `preflight` | Score the base and both teachers on all 80 RLLA prompts and run the base gradient probe. Its elapsed time is in `probes/base_0/timing.json`. Multiply by 13 for a rough estimate of the probe portion of a full study. |
| `train` | Run preflight and train all five jobs sequentially with checkpoint checks. |
| `probe` | Analyze the base and saved distillation checkpoints. |
| `eval` | Evaluate the base, both teachers and five final models and generate comparison files. |
| `all` | Run smoke, preflight, training, probes and evaluation. |

Preflight prints the greedy tool reward and valid-format rate. As a historical check, the saved accuracy specialist previously had around 1.67 tool reward and 0/80 format passes. The format specialist had around 1.55 and 78/80. Investigate large differences in the full preflight. Short smoke scores are unreliable.

## What is compared

Every full job uses seed 42, a balanced GDPO reward, 150 updates, learning rate 0.000001, 32 prompts per update and eight responses per prompt. The response limit is 1,024 tokens. Distillation adds a KL term with coefficient one, averaged over valid response tokens across the global batch.

| Job | Teacher signal |
|---|---|
| GDPO control | No distillation |
| Simultaneous full forward KL | Mean probability of both teachers over the whole vocabulary |
| Balanced full forward KL | One teacher per rollout, 128 rollouts per teacher per update |
| Matched forward KL | KL(teacher ‖ student) on the mixed teachers' top 16 |
| Matched reverse KL | KL(student ‖ teacher) on the same support rule |

For the matched pair, average the two full probability distributions first, take the 16 most probable IDs and resolve ties by lower token ID. Renormalize each distribution separately on those IDs. The logged retained masses show how much probability each distribution originally assigned to that set. Top 16 affects the loss only.

## Read the results

The default output directory is `checkpoints/two-teacher`. Set `CMOPD_OUTPUT` to move it. Preserve the volume and the same absolute paths across restarts. The study and smoke outputs are in `study/seed_42` and `smoke/seed_42`. Repeat the same command to retry. Completed jobs with valid exports are skipped. Incomplete training uses verl checkpoint resume. Changes to model sources or experiment settings need a new output directory. No weights are uploaded. Back up the persistent volume before deleting it.

- **Start with `comparison.csv`**. Each column is a model. Look at `rlla/call/joint/avg@8` for reliability and `bfcl/all/ast/pass@8` for how often at least one answer is right. Rates are fractions between zero and one. `paired.json` gives first-model minus second-model differences and 95% intervals from 2,000 paired prompt resamples. These describe prompt uncertainty for one training seed.
- **Check the raw evidence** in `eval/<model>/<benchmark>/`. Each row contains one greedy answer followed by eight independent samples at temperature 1, top-p 1, without a top-k filter. Pass@8 counts any success and avg@8 counts the fraction that passed among those same eight. Duplicates and failures stay in the denominator. `decoding.json` records generation time. W&B receives training and evaluation metrics.
- **RLLA** uses the original reward function. Joint success requires full tool credit and valid format in the same response on the 71 tool prompts. For the nine no-call prompts, abstention requires a nonempty response block with no tool-call tags. Format is also reported separately. Average continuous rewards use all 80 prompts.
- **BFCL** uses the v4 non-live Python subset bundled with bfcl-eval 2026.3.23. The fixed prompt requests JSON calls in one tool-call block. The official AST checker scores simple_python, multiple, parallel and parallel_multiple. The updated scorer accepts bare JSON as well as tagged calls. The original parser is available as `tagged_ast`. See [offline rescoring and the expanded benchmarks](BENCHMARKS.md) for archived runs. Invalid calls fail. These are prompted subset results with additional sampling metrics. They cannot be quoted as an overall leaderboard score.
- **Check the gradient prediction** in `probes/<student>_<step>/balanced.svg` and the adjacent `report.json`. The shared base is step 0. Each distilled student is probed at 50, 100 and 150 on its own frozen rollouts. Compare the direct relative bias and the observed and predicted relative RMS errors at 1 through 512 draws. For negligible bias, multiplying the draws by four should roughly halve the error. The 32 repetitions vary assignments only. The probe uses early, middle and late normalization parameters plus the final normalization weight. Rank files hold the IDs, masks and gradient contributions. Pooled forward, probability reverse and logit reverse are historical controls. The new matched pair also records losses and retained masses on the same prefixes.
- **Check clipping** in the two full-forward jobs under `replay/step_{0,50,100}/comparison.json`. The same batch and GDPO advantages are used with both teachers, a balanced assignment and its complement. Compare the pair's mean with the simultaneous result before clipping, after clipping and after a virtual AdamW update using the live moments. This is one complementary pair per checkpoint. It does not estimate the full distribution of nonlinear updates. Initial optimizer moments are zero. Later moments are in the corresponding actor checkpoints.
- **Check cost** in each job's `metrics.jsonl`. Exclude updates 1, 51 and 101 from ordinary training speed comparisons because replay adds three backward passes there. The teacher forward timer includes KL computation and synchronization, and excludes backward recomputation. Validation records and full model and optimizer checkpoints are saved in the job directory.
