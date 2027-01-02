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

"""Sequential 3B forward student-top-32 training, teacher profiling and paired evaluation."""

import argparse
import csv
import fcntl
import json
import math
import os
import subprocess
import tarfile
import time
from pathlib import Path
from statistics import mean

from . import api_bank, benchmarks, extend, pb, phase1, scale, two
from .experiments import TOP32_RUNS
from .publish import training_env
from .restore import write_json
from .run import ROOT, export_path, overrides, prepare, train

FULL = ("smopd-forward-42", "pb-forward-42")
SIM, PB = (run.name for run in TOP32_RUNS)
CONTRASTS = ((PB, SIM), (FULL[1], FULL[0]), (SIM, FULL[0]), (PB, FULL[1]))


def read_steps(path, steps):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if [r["step"] for r in rows] != list(range(1, steps + 1)):
        raise ValueError(f"Incomplete or duplicated updates in {path}")
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def profile(args, run):
    """Sum GPU work across ranks, take maximum device memory, retain wall time separately."""
    folder = args.root / run.name
    ranks = [read_steps(folder / f"profile/rank_{i}.jsonl", args.steps) for i in range(args.gpus)]
    metrics = read_steps(folder / "metrics.jsonl", args.steps)
    wall = json.loads((folder / "wall.json").read_text())["seconds"]
    if not math.isfinite(wall) or wall <= 0:
        raise ValueError("Invalid training wall time")
    factor = 2 if run.schedule == "smopd" else 1
    rows = []
    for i, record in enumerate(metrics):
        data = record["data"]
        parts = [rank[i] for rank in ranks]
        if [part["rank"] for part in parts] != list(range(args.gpus)):
            raise ValueError("Wrong GPU rank in teacher profile")
        row = dict(step=i + 1, actor_s=data["timing_s/update_actor"], step_s=data["timing_s/step"])
        for key in (
            "sequences",
            "input_tokens",
            "response_tokens",
            "teacher_rows",
            "teacher_tokens",
            "padded_teacher_tokens",
            "supervised_tokens",
            "head_tokens",
            "encoder_ms",
            "head_ms",
        ):
            row[key] = sum(part[key] for part in parts)
        for key in ("teacher_weight_bytes", "max_teacher_logits_bytes", "actor_peak_bytes", "actor_reserved_bytes"):
            row[key] = max(part[key] for part in parts)
        # Validate against separately logged assignment counts before comparing speeds.
        assigned = [data[f"actor/{role}_teacher_rows"] for role in ("accuracy", "format")]
        expected = (8 if args.smoke else args.batch) * 8
        if assigned != [expected * factor // 2] * 2 or not (
            row["sequences"] == expected
            and row["teacher_rows"] == expected * factor
            and row["teacher_tokens"] == row["input_tokens"] * factor <= row["padded_teacher_tokens"]
            and row["supervised_tokens"] == row["response_tokens"] * factor <= row["head_tokens"]
            and row["supervised_tokens"] == sum(data[f"actor/{role}_teacher_tokens"] for role in ("accuracy", "format"))
        ):
            raise ValueError(f"Invalid teacher accounting at {run.name} step {i + 1}: {row}")
        row["teacher_gpu_s"] = (row["encoder_ms"] + row["head_ms"]) / 1000
        if not all(math.isfinite(v) and v > 0 for v in row.values()) or not math.isfinite(data["actor/cmopd_kl"]):
            raise ValueError(f"Invalid measurement at {run.name} step {i + 1}")
        rows.append(row)
    write_csv(folder / "updates.csv", rows)

    def total(key):
        return sum(row[key] for row in rows)

    # Exclude setup-heavy early steps and final validation/export from steady-state rates.
    steady = rows if args.smoke else rows[5:-1]
    result = dict(
        training_wall_s=wall,
        step_s=total("step_s"),
        actor_s=total("actor_s"),
        steady_mean_step_s=mean(row["step_s"] for row in steady),
        steady_mean_actor_s=mean(row["actor_s"] for row in steady),
        teacher_gpu_s=total("teacher_gpu_s"),
        encoder_gpu_s=total("encoder_ms") / 1000,
        head_gpu_s=total("head_ms") / 1000,
        teacher_gpu_s_per_million_input_tokens=1e6 * total("teacher_gpu_s") / total("input_tokens"),
        teacher_gpu_s_per_million_response_tokens=1e6 * total("teacher_gpu_s") / total("response_tokens"),
        teacher_tokens_per_input_token=total("teacher_tokens") / total("input_tokens"),
    )
    for key in (
        "input_tokens",
        "response_tokens",
        "teacher_rows",
        "teacher_tokens",
        "padded_teacher_tokens",
        "supervised_tokens",
        "head_tokens",
    ):
        result[key] = total(key)
    for key in ("teacher_weight", "max_teacher_logits", "actor_peak", "actor_reserved"):
        result[key + "_gib"] = max(row[key + "_bytes"] for row in rows) / 1024**3
    write_json(folder / "performance.json", result)
    return result


def compare(root, results):
    rows = []
    for key, sim in results[SIM].items():
        value = results[PB][key]
        rows.append(
            dict(
                metric=key,
                smopd=sim,
                pb_mopd=value,
                pb_minus_smopd=value - sim,
                pb_reduction_pct=100 * (1 - value / sim),
            )
        )
    write_csv(root / "efficiency.csv", rows)


def train_one(args, run):
    folder = args.root / run.name
    final = export_path(args.root, run.name, args.steps)

    def launch(command, **kwargs):
        started = time.monotonic()
        subprocess.run(command, check=True, **kwargs)
        write_json(folder / "wall.json", {"seconds": time.monotonic() - started})

    train(run, args, overrides(run, args), final, folder, launcher=launch)
    scale.check_export(final)
    return final, profile(args, run)


def evaluate(args, name, model):
    two.evaluate(args, {name: model}, scale.BENCHES)
    folder = args.root / "eval" / name
    metrics = {}
    for bench in scale.BENCHES:
        row = json.loads((folder / bench / "metrics.json").read_text())
        if not row or not all(math.isfinite(v) for v in row.values()):
            raise ValueError(f"Invalid {bench} results for {name}")
        metrics.update(row)
    two.publish_metrics(args, folder, metrics)


def archive(directory, root):
    target = directory.parent / "phase2-results.tar.gz"
    files = [
        directory / "3b/models/sources.json",
        root / "design.json",
        root / "comparison.csv",
        root / "paired.json",
        root / "efficiency.csv",
        root / "completed.json",
    ]
    for name in (SIM, PB):
        folder = root / name
        files.extend(
            folder / k for k in ("updates.csv", "performance.json", "wall.json", "metrics.jsonl", "overrides.json")
        )
        files.extend(folder / f"profile/rank_{i}.jsonl" for i in (0, 1))
    for name in (SIM, PB, *FULL):
        for bench in scale.BENCHES:
            files.extend((root / "eval" / name / bench).glob("*.json*"))
    tmp = target.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as tar:
        for f in files:
            if not f.is_file() or f.is_symlink():
                raise ValueError(f"Missing or invalid file {f}")
            tar.add(f, arcname=f.relative_to(directory.parent), recursive=False)
    tmp.replace(target)
    print(f"Results archive ready: {target}", flush=True)


def publish(args, results):
    if not args.wandb:
        return
    import wandb

    root = args.root
    with wandb.init(
        project=os.environ.get("WANDB_PROJECT", "c-mopd"),
        group=args.group,
        name="phase2-3b-efficiency",
        id=training_env(ROOT, root, args)["WANDB_RUN_ID"],
        resume="allow",
        dir=str(root),
    ) as tracking:
        metrics = {}
        for key, value in results[SIM].items():
            metrics[f"smopd/{key}"] = value
            metrics[f"pb_mopd/{key}"] = results[PB][key]
            metrics[f"reduction_pct/{key}"] = 100 * (1 - results[PB][key] / value)
        tracking.log(metrics)
        files = ["design.json", "comparison.csv", "paired.json", "efficiency.csv", "completed.json"]
        for name in (SIM, PB):
            files.extend(
                f"{name}/{file}"
                for file in ("updates.csv", "performance.json", "profile/rank_0.jsonl", "profile/rank_1.jsonl")
            )
        for file in files:
            tracking.save(str(root / file), base_path=str(root), policy="now")


def stage(directory, teachers, refs, sources, smoke, logging, hardware):
    args = extend.configure(directory, "3b", 42, 2, logging, smoke)
    args.group = "phase2-3b-forward-top32-seed-42"
    args.teachers = teachers
    args.profile_teachers = True
    root = args.root
    manifest = root / "design.json"
    design = dict(
        version=1,
        steps=args.steps,
        seed=42,
        hardware=hardware,
        models=pb.SOURCES["3b"],
        references=sources,
        students=[SIM, PB],
        benchmarks=scale.BENCHES,
        student_topk=32,
        rollouts=8,
        chunk_size=args.chunk_size,
        prompts_per_step=8 if smoke else args.batch,
        support="student top 32, normalize teachers individually before mixing",
        instrumentation="CUDA events per encoder group and head chunk, both ranks",
    )
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(design)):
        raise ValueError("Phase 2 design changed. Choose a fresh --output.")
    write_json(manifest, design)
    results = {}
    for run in TOP32_RUNS:
        print(f"{'Smoke' if smoke else 'Study'}: {run.name}, {args.steps} steps", flush=True)
        final, results[run.name] = train_one(args, run)
        print(f"Profiling verified for {run.name}: {results[run.name]}", flush=True)
        evaluate(args, run.name, final)
    compare(root, results)
    for name, path in refs.items():
        print(f"Evaluating frozen full-vocabulary reference {name}", flush=True)
        evaluate(args, name, path)
    names = [SIM, PB, *refs]
    benchmarks.summary(args, names, scale.BENCHES, contrasts=CONTRASTS)
    write_json(
        root / "completed.json",
        dict(
            training_runs=len(results),
            steps_per_run=args.steps,
            evaluations=len(names) * len(scale.BENCHES),
            smoke=smoke,
        ),
    )
    if not smoke:
        archive(directory, root)
        publish(args, results)
        print("Phase 2 complete.", flush=True)


def study(directory, smoke_only, logging):
    import torch
    from huggingface_hub import HfApi

    if torch.cuda.device_count() != 2:
        raise SystemExit("Phase 2 requires exactly two visible GPUs")
    os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
    hardware = dict(gpus=[torch.cuda.get_device_name(i) for i in range(2)], torch=str(torch.__version__))
    print(hardware, flush=True)
    if logging and not os.environ.get("WANDB_API_KEY"):
        raise SystemExit("Set WANDB_API_KEY or use --no-wandb")
    token = os.environ.get("HF_TOKEN") or True
    sources = {} if smoke_only else phase1.resolve_students(HfApi(token=token), FULL, {})
    teachers = extend.restore_models(directory.parent, directory, "3b", False, refs=pb.SOURCES["3b"])
    models = directory / "3b/models"
    refs = {
        name: phase1.download_student(models / name, models / "base", spec, token) for name, spec in sources.items()
    }
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    prepare(directory / "data")
    api_bank.tasks(directory / "data/api-bank")
    stage(directory, teachers, {}, {}, True, False, hardware)
    if not smoke_only:
        stage(directory, teachers, refs, sources, False, logging, hardware)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "smoke", "all"), default="plan", nargs="?")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args(argv)
    directory = args.output.resolve() / "phase2"
    if args.mode == "plan":
        print("2 GPUs | Qwen2.5-3B | seed 42 | frozen Hugging Face teachers | smoke both methods")
        for name in (SIM, PB):
            print(f"Train + profile {name} for 150 steps, then evaluate {', '.join(scale.BENCHES)}")
        print("Evaluate existing SMOPD and PB-MOPD forward-full students. 12 evaluations. No teacher training.")
        return
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        study(directory, args.mode == "smoke", args.mode == "all" and not args.no_wandb)


if __name__ == "__main__":
    main()
