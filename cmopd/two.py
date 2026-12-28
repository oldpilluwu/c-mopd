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

"""Seed-42 two-teacher study on one four- or eight-GPU pod. No teacher training or uploads."""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from .evaluate import collect, paired
from .experiments import TWO_TEACHER_RUNS
from .publish import training_env
from .restore import restore, write_json
from .run import ROOT, export_path, overrides, parse_args, prepare, train, verify_export

MODES = ("plan", "restore", "smoke", "preflight", "train", "probe", "eval", "all")


def configure(output, smoke, wandb, gpus=8, *, seed=42):
    options = ["--output", str(output), "--seed", str(seed), "--teacher-seed", "42"]
    if smoke:
        options.append("--smoke")
    if wandb:
        options.append("--wandb")
    args = parse_args(options)
    args.two_teacher = True
    args.gpus = gpus
    args.group = f"two-{'smoke' if smoke else 'study'}-seed-{seed}"
    args.models = output.resolve() / "models"
    args.base = args.models / "base"
    args.teachers = [args.models / "accuracy", args.models / "format"]
    return args


def inference_env():
    env = os.environ.copy()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "WANDB_API_KEY", "RAY_ADDRESS"):
        env.pop(key, None)
    return env


def probe(args, name, student, students=TWO_TEACHER_RUNS):
    out = args.root / "probes" / name
    if (out / "report.json").is_file():
        return
    verify_export(student)
    print(f"Measuring gradients at {name}", flush=True)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={args.gpus}",
        "-m",
        "cmopd.probe",
        student,
        args.models,
        args.data,
        out,
        "--teachers",
        *args.teachers,
        "--matched-runs",
        *(run.name for run in students if run.renormalize_both),
    ]
    if args.smoke:
        cmd.append("--smoke")
    started = time.monotonic()
    subprocess.run(cmd, env=inference_env(), check=True)
    elapsed = time.monotonic() - started
    write_json(out / "timing.json", {"wall_seconds": elapsed, "gpus": args.gpus})
    print(f"Gradient probe {name} finished in {elapsed / 60:.1f} minutes on {args.gpus} GPUs", flush=True)


def evaluate(args, models, benchmarks):
    visible = os.getenv("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(args.gpus)))).split(",")
    if len(visible) != args.gpus:
        raise ValueError(f"Expected {args.gpus} device IDs in CUDA_VISIBLE_DEVICES")

    def evaluate_one(device, name, model):
        out = args.root / "eval" / name
        pending = [b for b in benchmarks if not (out / b / "metrics.json").is_file()]
        if not pending:
            return
        verify_export(model)
        cmd = [sys.executable, "-m", "cmopd.evaluate", model, args.base, args.data, out, *pending]
        if args.smoke:
            cmd.append("--smoke")
        env = inference_env()
        env["CUDA_VISIBLE_DEVICES"] = device.strip()
        subprocess.run(cmd, env=env, check=True)

    # Each worker owns its GPU until all its models have exited.
    items = list(models.items())

    def evaluate_device(index):
        for item in items[index :: args.gpus]:
            evaluate_one(visible[index], *item)

    with ThreadPoolExecutor(max_workers=args.gpus) as pool:
        list(pool.map(evaluate_device, range(args.gpus)))


def checkpoints(args, run):
    shards = 0 if getattr(args, "weights_only", False) else args.gpus
    for step in [2] if args.smoke else [50, 100, 150]:
        model = export_path(args.root, run.name, step)
        verify_export(model)
        for rank in range(shards):
            shard = model.parent / f"optim_world_size_{args.gpus}_rank_{rank}.pt"
            if not shard.is_file() or not shard.stat().st_size:
                raise RuntimeError(f"Missing optimizer shard {shard}")
        yield step, model


def publish_metrics(args, folder, metrics):
    if not args.wandb or (folder / "logged").is_file():
        return
    import wandb

    env = training_env(ROOT, folder, args)
    with wandb.init(
        project=os.environ.get("WANDB_PROJECT", "c-mopd"),
        name=f"eval-{folder.name}",
        group=args.group,
        id=env["WANDB_RUN_ID"],
        resume="allow",
        dir=str(folder),
    ) as run:
        run.log(metrics)
    (folder / "logged").touch()


def summarize(args, models):
    groups = {}
    for name in models:
        folder = args.root / "eval" / name
        rows = []
        for benchmark in ("rlla", "bfcl"):
            rows.extend(json.loads((folder / benchmark / "scores.json").read_text()))
        groups[name] = collect(rows)
        publish_metrics(args, folder, {k: mean(v.values()) for k, v in groups[name].items()})
    with (args.root / "comparison.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", *groups])
        for key in sorted(groups["base"]):
            writer.writerow([key, *[mean(g[key].values()) for g in groups.values()]])
    control, sim, routed, forward, reverse = [r.name for r in TWO_TEACHER_RUNS]
    comparisons = [
        (routed, sim),
        (reverse, forward),
        (sim, control),
        (routed, control),
        (forward, control),
        (reverse, control),
    ]
    write_json(args.root / "paired.json", {f"{a}_minus_{b}": paired(groups[a], groups[b]) for a, b in comparisons})


def study(args, mode, *, students=TWO_TEACHER_RUNS, final_eval=None):
    initial = dict(base=args.base, accuracy=args.teachers[0], format=args.teachers[1])
    models = {**initial, **{r.name: export_path(args.root, r.name, args.steps) for r in students}}
    if mode in ("smoke", "all", "preflight", "train"):
        evaluate(args, initial, ["rlla"])
        for name in initial:
            metrics = json.loads((args.root / "eval" / name / "rlla/metrics.json").read_text())
            print(
                name,
                "greedy tool",
                metrics["rlla/all/accuracy_reward/greedy"],
                "format",
                metrics["rlla/all/format/greedy"],
                flush=True,
            )
    if mode != "eval":
        probe(args, "base_0", args.base, students)
    if mode == "preflight":
        return
    for run in students:
        if mode in ("smoke", "all", "train"):
            print(f"Training {run.name} for {args.steps} updates", flush=True)
            train(run, args, overrides(run, args), models[run.name], args.root / run.name)
        if mode != "eval":
            for step, path in checkpoints(args, run):
                if run.schedule and mode != "train":
                    probe(args, f"{run.name}_{step}", path, students)
    if mode in ("smoke", "all", "eval"):
        if final_eval is not None:
            final_eval(args, models)
            return
        evaluate(args, models, ["rlla", "bfcl"])
        summarize(args, models)
        print("Results in", args.root, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES, nargs="?", default="plan")
    parser.add_argument(
        "--output", type=Path, default=Path(os.getenv("CMOPD_OUTPUT", ROOT / "checkpoints/two-teacher"))
    )
    parser.add_argument("--no-wandb", action="store_true")
    cli = parser.parse_args(argv)
    args = configure(cli.output, cli.mode == "smoke", not cli.no_wandb)
    if cli.mode == "plan":
        print(f"Output {args.root}\nRead-only HF restore for Qwen and seed-42 accuracy and format specialists")
        for run in TWO_TEACHER_RUNS:
            print(run.name, "150 updates, 32 prompts x 8")
        print("Gradient probes at 0/50/100/150. Greedy, pass@8 and avg@8 on RLLA and BFCL v4 subset.")
        return
    if cli.mode != "restore":
        import torch

        args.gpus = torch.cuda.device_count()
        if args.gpus not in (4, 8):
            raise SystemExit(f"Expected four or eight visible GPUs, detected {args.gpus}")
        print(f"Using {args.gpus} GPUs with eight responses per prompt", flush=True)
        if args.wandb and cli.mode not in ("probe", "preflight") and not os.getenv("WANDB_API_KEY"):
            raise SystemExit("Set WANDB_API_KEY or use --no-wandb")
    prepare(args.data)
    restore(args.models)
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    if cli.mode == "restore":
        return
    if cli.mode == "all":
        study(configure(cli.output, True, args.wandb, args.gpus), "smoke")
    study(args, cli.mode)


if __name__ == "__main__":
    main()
