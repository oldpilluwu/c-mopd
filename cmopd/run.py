# Copyright 2026 Individual Contributor
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Plan by default. Use --execute inside the pinned verl training environment."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

from .experiments import EXPERIMENTS, FULL_STEP_RUNS, FUSION_RUNS, LOGIT_REVERSE, RUNS, STUDENT_REVERSE_RUNS
from .publish import hub_client, training_env, upload_teacher

ROOT = Path(__file__).resolve().parents[1]
TOOLRL = "https://raw.githubusercontent.com/qiancheng0/ToolRL/8cee13ec0ca72f0461da372a93a6fd8140dbb840/dataset/rlla_4k"
HASHES = {
    "train": "f2e728ad4a379550887711870db5f97154a0ecc45efbe5d43db8a99dc3b9e1c8",
    "test": "f7f300ebe755fd04985c83e18097d5a94a08619d72809fe06128ed3f00da7554",
}


def prepare(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for split, digest in HASHES.items():
        file = directory / f"{split}.parquet"
        if file.exists():
            payload = file.read_bytes()
        else:
            with urlopen(f"{TOOLRL}/{file.name}", timeout=90) as response:
                payload = response.read()
        if hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError(f"Unexpected ToolRL data at {file}. Use a fresh data directory.")
        if not file.exists():
            file.write_bytes(payload)


def export_path(root, name, steps):
    return root / name / f"global_step_{steps}" / "actor" / "huggingface"


def teacher_paths(root, teacher_seed, steps):
    source = root if teacher_seed is None else root.with_name(f"seed_{teacher_seed}")
    return [export_path(source, teacher.name, steps) for teacher in RUNS[:2]]


def verify_export(path):
    index = path / "model.safetensors.index.json"
    if not index.exists() and not (path / "model.safetensors").exists():
        raise FileNotFoundError(f"Missing HF weights in {path}")
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    if (
        not shards
        or not (path / "config.json").is_file()
        or not all(
            Path(s).name == s and s.endswith(".safetensors") and (path / s).is_file() and (path / s).stat().st_size
            for s in shards
        )
    ):
        raise RuntimeError(f"Incomplete HF export in {path}")


def needs_replay(run):
    return run.k is None or run.schedule == "prompt_balanced" or run in (*STUDENT_REVERSE_RUNS, LOGIT_REVERSE)


def overrides(run, args):
    batch = 8 if args.smoke else args.batch
    seed = args.seed
    out = args.root / run.name
    model = "actor_rollout_ref.model"
    actor = "actor_rollout_ref.actor"
    rollout = "actor_rollout_ref.rollout"
    opts = {
        "algorithm.adv_estimator": "gdpo",
        "+algorithm.gdpo_reward_keys": ["accuracy_reward", "format_reward"],
        "+algorithm.gdpo_reward_weights": list(run.weights),
        "algorithm.use_kl_in_reward": False,
        "distillation.enabled": False,
        "data.train_files": [str(args.data / "train.parquet")],
        "data.val_files": [str(args.data / "test.parquet")],
        "data.train_batch_size": batch,
        "data.seed": seed,
        "data.max_prompt_length": 8192,
        "data.max_response_length": 128 if args.smoke else 1024,
        "data.filter_overlong_prompts": True,
        "data.truncation": "error",
        f"{model}.path": str(getattr(args, "base", "Qwen/Qwen2.5-1.5B-Instruct")),
        f"{model}.use_fused_kernels": False,
        f"{model}.enable_gradient_checkpointing": True,
        f"{model}.use_remove_padding": True,
        f"{actor}.strategy": "fsdp",
        f"{actor}.ppo_mini_batch_size": batch,
        f"{actor}.ppo_epochs": 1,
        f"{actor}.optim.lr": 1e-6,
        f"{actor}.fsdp_config.seed": seed,
        f"{actor}.data_loader_seed": seed,
        f"{actor}.ppo_max_token_len_per_gpu": 10240,
        f"{actor}.use_dynamic_bsz": True,
        f"{actor}.use_kl_loss": False,
        f"{actor}.loss_agg_mode": "token-mean",
        f"{actor}.checkpoint.save_contents": ["model", "optimizer", "extra", "hf_model"],
        f"{actor}.checkpoint.load_contents": ["model", "optimizer", "extra"],
        f"{rollout}.name": "vllm",
        f"{rollout}.tensor_model_parallel_size": 1,
        f"{rollout}.gpu_memory_utilization": 0.35,
        f"{rollout}.n": 8,
        f"{rollout}.temperature": 1.0,
        f"{rollout}.top_p": 1.0,
        f"{rollout}.seed": seed,
        f"{rollout}.log_prob_max_token_len_per_gpu": 10240,
        f"{rollout}.val_kwargs.do_sample": False,
        f"{rollout}.val_kwargs.temperature": 0.0,
        f"{rollout}.val_kwargs.top_p": 1.0,
        f"{rollout}.val_kwargs.n": 1,
        "reward.reward_manager.name": "gdpo",
        "reward.custom_reward_function.path": str(ROOT / "cmopd/rlla.py"),
        "reward.custom_reward_function.name": "compute_score",
        "trainer.project_name": os.getenv("WANDB_PROJECT", "cmopd") if args.wandb else "cmopd",
        "trainer.experiment_name": run.name,
        "trainer.default_local_dir": str(out),
        "trainer.logger": ["console", "file", "wandb"] if args.wandb else ["console", "file"],
        "trainer.nnodes": 1,
        "trainer.n_gpus_per_node": getattr(args, "gpus", 8),
        "trainer.total_training_steps": args.steps,
        "trainer.total_epochs": args.steps,
        "trainer.save_freq": min(args.steps, 25),
        "trainer.max_actor_ckpt_to_keep": 2,
        "trainer.val_before_train": False,
        "trainer.test_freq": min(args.steps, 25),
        "trainer.resume_mode": "auto",
        "trainer.v1.trainer_mode": "sync",
        "ray_kwargs.ray_init.runtime_env.py_executable": sys.executable,
        "+ray_kwargs.ray_init.runtime_env.env_vars.VERL_FILE_LOGGER_PATH": str(out / "metrics.jsonl"),
    }
    if getattr(args, "two_teacher", False):
        opts["trainer.save_freq"] = min(args.steps, 50)
        opts["trainer.max_actor_ckpt_to_keep"] = 3
        opts["trainer.validation_data_dir"] = str(out / "validation")
    if getattr(args, "weights_only", False):
        opts[f"{actor}.checkpoint.save_contents"] = ["hf_model"]
        opts[f"{actor}.checkpoint.load_contents"] = []
        opts["trainer.resume_mode"] = "disable"
    if run.schedule:
        params = {
            "experiment": run.name,
            "accuracy_path": str(args.teachers[0]),
            "format_path": str(args.teachers[1]),
            "seed": seed,
            "chunk_size": args.chunk_size,
            "coefficient": 1.0,
        }
        if run.schedule == "prompt_balanced":
            params["prompt_balanced"] = True
        if getattr(args, "two_teacher", False):
            params["instrument"] = True
            if getattr(args, "profile_teachers", False):
                params["profile_dir"] = str(out / "profile")
                opts["trainer.save_freq"] = args.steps
                opts["trainer.test_freq"] = args.steps
            elif needs_replay(run):
                params["replay_dir"] = str(out / "replay")
        opts.update({f"+{actor}.cmopd.{k}": v for k, v in params.items()})
    return [f"{k}={json.dumps(v)}" for k, v in opts.items()]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--only", choices=EXPERIMENTS, action="append", help="Repeat to select runs in study order")
    selection.add_argument("--fusion", action="store_true", help="Run just the four additional SMOPD fusion variants")
    selection.add_argument("--full-step", action="store_true", help="Run both step schedules with full forward KL")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--teacher-seed", type=int, help="Reuse this seed's specialists and skip teacher training and publication"
    )
    parser.add_argument("--batch", type=int, default=32, help="Prompts per optimizer update")
    parser.add_argument("--chunk-size", type=int, default=256, help="Response tokens per KL chunk")
    parser.add_argument("--data", type=Path, default=ROOT / "data/rlla_4k")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints/cmopd")
    parser.add_argument("--smoke", action="store_true", help="Two updates in a separate checkpoint tree")
    parser.add_argument("--prepare", action="store_true", help="Fetch and verify ToolRL even in plan mode")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="Launch training sequentially on eight visible GPUs")
    mode.add_argument("--upload-only", action="store_true", help="Publish completed teachers without training")
    parser.add_argument("--wandb", action="store_true", help="Enable verl's Weights & Biases logger")
    parser.add_argument("--upload-teachers", action="store_true", help="Upload each final teacher after training")
    parser.add_argument("--verbose", action="store_true", help="Show every Hydra override")
    args = parser.parse_args(argv)
    if (args.fusion or args.full_step) and (args.upload_only or args.upload_teachers):
        parser.error("These comparisons use existing specialists and cannot publish teachers")
    if args.teacher_seed is not None:
        if args.teacher_seed < 0 or args.upload_only or args.upload_teachers:
            parser.error("--teacher-seed requires a nonnegative seed and cannot be combined with uploads")
        if args.only and any(r.name in args.only for r in RUNS[:2]):
            parser.error("--teacher-seed cannot select teacher training runs")
    if args.smoke and (args.upload_only or args.upload_teachers):
        parser.error("Smoke checkpoints cannot be published")
    if args.upload_only and args.only and any(name not in {r.name for r in RUNS[:2]} for name in args.only):
        parser.error("--upload-only accepts specialist teacher names only")
    if args.batch < 1 or args.chunk_size < 1 or args.seed < 0:
        parser.error("Batch and chunk size must be positive; seed must be nonnegative")
    args.data = args.data.resolve()
    args.root = args.output.resolve() / ("smoke" if args.smoke else "study") / f"seed_{args.seed}"
    args.steps = 2 if args.smoke else 150
    args.teachers = teacher_paths(args.root, args.teacher_seed, args.steps)
    return args


def train(run, args, options, final, out, *, launcher=None):
    marker = out / "completed"
    manifest = out / "overrides.json"
    if manifest.exists() and json.loads(manifest.read_text()) != options:
        raise RuntimeError(f"Configuration changed in {out}. Use a different --output directory.")
    if marker.exists():
        verify_export(final)
        return
    if run.schedule:
        for path in args.teachers:
            verify_export(path)
    out.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(options, indent=2))
    metrics = out / "metrics.jsonl"
    if metrics.exists():
        # The verl file logger truncates its destination on each restart.
        metrics.rename(out / f"metrics-{metrics.stat().st_mtime_ns}.jsonl")
    env = training_env(ROOT, out, args)
    # Forward the transport setting to Ray explicitly. Keep runtime-only options
    # out of overrides.json so failed runs can retry without changing the study.
    command = [sys.executable, "-m", "verl.trainer.main_ppo", *options]
    if "NCCL_NVLS_ENABLE" in env:
        command.append(
            f"+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_NVLS_ENABLE={json.dumps(env['NCCL_NVLS_ENABLE'])}"
        )
    if launcher is None:
        subprocess.run(command, cwd=ROOT, env=env, check=True)
    else:
        launcher(command, cwd=ROOT, env=env)
    verify_export(final)
    marker.touch()


def main(argv=None):
    args = parse_args(argv)
    if args.execute:
        import torch

        if torch.cuda.device_count() != 8:
            raise SystemExit("Expected exactly eight visible CUDA devices on one node")
        if args.wandb and not os.getenv("WANDB_API_KEY"):
            raise SystemExit("Set WANDB_API_KEY on the pod before training.")
    if args.prepare or args.execute:
        prepare(args.data)
    if args.fusion:
        runs = FUSION_RUNS
    elif args.full_step:
        runs = FULL_STEP_RUNS
    elif args.only:
        runs = [run for run in EXPERIMENTS.values() if run.name in args.only]
    else:
        runs = RUNS if args.teacher_seed is None else RUNS[2:]
    if not any(run in RUNS[:2] for run in runs) and any(run.schedule for run in runs):
        teacher_seed = args.seed if args.teacher_seed is None else args.teacher_seed
        print(f"Student seed {args.seed}, fixed teacher seed {teacher_seed}", flush=True)
        if args.execute:
            # Fail before spending a baseline run on a pod missing the specialists.
            for path in args.teachers:
                verify_export(path)
    if args.upload_only:
        runs = [run for run in runs if run in RUNS[:2]]
    publish = args.upload_only or (args.execute and args.upload_teachers)
    hub = hub_client() if publish and any(r in RUNS[:2] for r in runs) else None
    failed = []
    for run in runs:
        options = overrides(run, args)
        print(f"{run.name}   {args.steps} updates   GDPO {run.weights}", flush=True)
        if args.verbose:
            print("\n".join(options))
        final = export_path(args.root, run.name, args.steps)
        out = args.root / run.name
        if args.execute:
            train(run, args, options, final, out)
        if hub and run in RUNS[:2]:
            try:
                upload_teacher(*hub, run, args.seed, final, out)
            except Exception as exc:
                # Preserve the expensive local training result and allow other jobs to proceed.
                failed.append(run.name)
                print(f"Upload failed for {run.name} ({type(exc).__name__}): {exc}", file=sys.stderr)
    if failed:
        raise SystemExit(f"Retry with --upload-only and the same seed/output: {', '.join(failed)}")


if __name__ == "__main__":
    main()
