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

"""Complete the two-teacher matrix without training specialists or modifying earlier studies."""

import argparse
import json
import os
import tarfile
from pathlib import Path

from . import api_bank, benchmarks, scale, two
from .experiments import LOGIT_REVERSE, STUDENT_REVERSE_RUNS
from .publish import hub_client, upload_export
from .restore import BASE, restore, write_json
from .run import ROOT, export_path, needs_replay, overrides, prepare, teacher_paths, train, verify_export

STUDENTS = (*scale.STUDENTS, LOGIT_REVERSE)
JOBS = (
    ("3b", 42, (LOGIT_REVERSE,)),
    ("3b", 43, STUDENTS),
    ("1.5b", 42, (*STUDENT_REVERSE_RUNS, LOGIT_REVERSE)),
)


def configure(directory, size, seed, gpus, wandb, smoke=False):
    args = two.configure(directory / size, smoke, wandb and not smoke, gpus, seed=seed)
    args.group = f"extension-{size}-{'smoke' if smoke else 'study'}-seed-{seed}"
    args.weights_only = True
    args.data = directory / "data"
    return args


def sources(parent, size):
    """Reuse the previous base revision, teacher upload receipts and benchmark source pins when available."""
    large = size == "3b"
    old = parent / ("two-teacher-3b" if large else "benchmarks")
    manifest = old / "models/sources.json"
    prior = json.loads(manifest.read_text()) if manifest.exists() else {}
    prefix = "CMOPD_3B_" if large else "CMOPD_"
    owner = os.getenv("CMOPD_HF_OWNER", "oldpilluwu")
    refs = {}
    for role in ("base", "accuracy", "format"):
        key = prefix + role.upper()
        prev = prior.get(role, {})
        if role == "base":
            repo = scale.BASE if large else BASE
        else:
            receipt = old / f"study/seed_42/teacher_{role}_gdpo/hf_upload.json"
            if large and receipt.is_file():
                info = json.loads(receipt.read_text())
                prev = dict(repo=info["repo_id"], revision=info["revision"])
            default = f"{owner}/c-mopd-{'3b-' if large else ''}teacher-{role}-seed-42"
            repo = os.getenv(key + "_REPO", prev.get("repo", default))
        revision = prev.get("revision") if repo == prev.get("repo") else None
        refs[role] = (repo, os.getenv(key + "_REVISION", revision))
    return refs


def restore_models(parent, directory, size, local_3b, *, refs=None):
    models = directory / size / "models"
    if size == "3b" and local_3b:
        old = parent / "two-teacher-3b/study/seed_42"
        paths = restore(models, base_only=scale.BASE)
        paths["accuracy"], paths["format"] = teacher_paths(old, None, 150)
    else:
        paths = restore(models, sources=refs or sources(parent, size))
    for path in paths.values():
        if size == "3b":
            scale.check_export(path)
        else:
            verify_export(path)
            cfg = json.loads((path / "config.json").read_text())
            if (cfg["model_type"], cfg["hidden_size"], cfg["num_hidden_layers"]) != ("qwen2", 1536, 28):
                raise ValueError(f"Expected Qwen2.5-1.5B at {path}")
    return [paths["accuracy"], paths["format"]]


def run_stage(args, students, *, sequential=False):
    """Smoke and full studies have separate manifests, checkpoint trees and completion markers."""
    manifest = args.root / "design.json"
    design = dict(
        jobs=[run.name for run in students],
        teachers=[str(p) for p in args.teachers],
        seed=args.seed,
        teacher_seed=42,
        gpus=args.gpus,
        steps=args.steps,
        weights_only=True,
        benchmarks=list(scale.BENCHES),
    )
    if manifest.exists() and json.loads(manifest.read_text()) != design:
        raise ValueError(f"Training design changed in {manifest}. Use a different output directory.")
    write_json(manifest, design)
    two.probe(args, "base_0", args.base, STUDENTS)
    models = {}
    for run in students:
        out = args.root / run.name
        final = export_path(args.root, run.name, args.steps)
        print(f"{args.group} | {run.name} | {args.steps} updates", flush=True)
        options = overrides(run, args)
        train(run, args, options, final, out)
        if needs_replay(run):
            for step in [0] if args.smoke else [0, 50, 100]:
                replay = out / f"replay/step_{step}/comparison.json"
                if not replay.is_file():
                    raise RuntimeError(f"Missing live optimizer replay at {replay}")
        for step, path in two.checkpoints(args, run):
            if run.schedule:
                two.probe(args, f"{run.name}_{step}", path, STUDENTS)
        models[run.name] = final
        if sequential:
            two.evaluate(args, {run.name: final}, scale.BENCHES)
    if not sequential:
        two.evaluate(args, models, scale.BENCHES)
    benchmarks.summary(args, list(models), scale.BENCHES)


def publish(directory):
    api, owner = hub_client()
    for size, seed, students in JOBS:
        root = directory / size / f"study/seed_{seed}"
        for run in students:
            path = export_path(root, run.name, 150)
            verify_export(path)
            prefix = "c-mopd-3b" if size == "3b" else "c-mopd"
            repo = f"{owner}/{prefix}-student-{run.name.replace('_', '-')}-seed-{seed}"
            upload_export(api, repo, run, seed, path, root / run.name)


def archive(directory, jobs=JOBS):
    """Pack results without W&B state, training checkpoints, raw gradient tensors or Hub cache."""
    dest = directory.parent / f"{directory.name}-results.tar.gz"
    temp = dest.with_suffix(".tmp")
    with tarfile.open(temp, "w:gz") as tar:
        paths = list(directory.glob("*.csv")) + list(directory.glob("*/models/sources.json"))
        for size, seed, runs in jobs:
            root = directory / size / f"study/seed_{seed}"
            paths.extend(root / name for name in ("design.json", "comparison.csv", "paired.json"))
            paths.extend(root.glob("probes/*/*.json"))
            for run in runs:
                paths.extend((root / run.name).glob("metrics*.jsonl"))
                paths.extend((root / run.name).glob("replay/*/comparison.json"))
                paths.extend(root / run.name / file for file in ("completed", "overrides.json"))
                for bench in scale.BENCHES:
                    paths.extend((root / "eval" / run.name / bench).glob("*.json*"))
        for path in paths:
            if path.is_file() and not path.is_symlink():
                tar.add(path, arcname=path.relative_to(directory.parent), recursive=False)
    temp.replace(dest)
    print(f"Download {dest}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=("plan", "smoke", "all", "upload"), default="plan")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints", help="Parent of extension and old studies")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--local-3b", action="store_true", help="Read both completed 3B teachers from the original pod")
    cli = parser.parse_args(argv)
    parent = cli.output.resolve()
    directory = parent / "extension"
    if cli.mode == "plan":
        print(f"Fixed seed-42 teachers | {directory} | one logit smoke per size")
        for size, seed, runs in JOBS:
            for run in runs:
                print(f"{size} seed {seed}: {run.name}")
        print("11 students x 150 updates | 32 prompts x 8 | 33 evaluations | no automatic uploads")
        return
    if cli.mode == "upload":
        publish(directory)
        return

    import torch

    gpus = torch.cuda.device_count()
    if gpus not in (2, 4, 8):
        raise SystemExit(f"Expected two, four or eight visible GPUs, detected {gpus}")
    if gpus == 2:
        os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
    logging = cli.mode == "all" and not cli.no_wandb
    if logging and not os.getenv("WANDB_API_KEY"):
        raise SystemExit("Set WANDB_API_KEY or use --no-wandb")
    # Verify both sizes before spending GPU time. Never pass the HF token to training or evaluation.
    teachers = {size: restore_models(parent, directory, size, cli.local_3b) for size in ("3b", "1.5b")}
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    prepare(directory / "data")
    api_bank.tasks(directory / "data/api-bank")
    for size, paths in teachers.items():
        args = configure(directory, size, 42, gpus, False, smoke=True)
        args.teachers = paths
        run_stage(args, (LOGIT_REVERSE,))
    if cli.mode == "smoke":
        return
    for size, seed, students in JOBS:
        args = configure(directory, size, seed, gpus, logging)
        args.teachers = teachers[size]
        run_stage(args, students)

    from .extension_report import summarize

    summarize(parent, JOBS)
    archive(directory)
    print(f"Completed all 11 runs. Results in {directory}", flush=True)


if __name__ == "__main__":
    main()
