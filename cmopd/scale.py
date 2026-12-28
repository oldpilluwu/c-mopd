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

"""Scale the seed-42 tool-use study to Qwen2.5-3B-Instruct with newly trained specialists."""

import argparse
import json
import os
from pathlib import Path

from . import api_bank, benchmarks, two
from .experiments import RUNS, STUDENT_REVERSE_RUNS, TWO_TEACHER_RUNS
from .publish import hub_client, upload_export
from .restore import restore, write_json
from .run import ROOT, export_path, overrides, prepare, teacher_paths, train, verify_export

BASE = "Qwen/Qwen2.5-3B-Instruct"
SPECIALISTS = tuple(RUNS[:2])
STUDENTS = tuple(r for r in TWO_TEACHER_RUNS if not r.reverse) + STUDENT_REVERSE_RUNS
JOBS = (*SPECIALISTS, *STUDENTS)
BENCHES = ("rlla", *benchmarks.BENCHMARKS)
MODES = ("plan", "smoke", "teachers", "train", "probe", "eval", "all", "upload")


def configure(directory, mode, gpus, wandb, weights_only):
    smoke = mode == "smoke"
    args = two.configure(directory, smoke, wandb and not smoke, gpus)
    args.teacher_seed = None
    args.data = directory / "data"
    args.group = f"scale-3b-{'smoke' if smoke else 'study'}-seed-42"
    args.teachers = teacher_paths(args.root, None, args.steps)
    args.weights_only = smoke or weights_only
    return args


def check_export(path):
    verify_export(path)
    cfg = json.loads((path / "config.json").read_text())
    if (cfg["model_type"], cfg["hidden_size"], cfg["num_hidden_layers"]) != ("qwen2", 2048, 36):
        raise ValueError(f"Expected a Qwen2.5-3B model in {path}")


def publish(args):
    api, owner = hub_client()
    for run in JOBS:
        path = export_path(args.root, run.name, args.steps)
        check_export(path)
        if run in SPECIALISTS:
            label = "teacher-accuracy" if run == SPECIALISTS[0] else "teacher-format"
        else:
            label = "student-" + run.name.replace("_", "-")
        repo = f"{owner}/c-mopd-3b-{label}-seed-{args.seed}"
        upload_export(api, repo, run, args.seed, path, args.root / run.name)


def final_eval(args, models):
    for path in models.values():
        check_export(path)
    two.evaluate(args, models, BENCHES)
    benchmarks.summary(args, list(models), BENCHES)


def run_stage(args, mode):
    # A completed smoke run must never supply teachers, probes or metrics to the study.
    training = mode in ("smoke", "all", "teachers", "train")
    if training:
        manifest = args.root / "design.json"
        design = dict(
            base=BASE,
            seed=args.seed,
            steps=args.steps,
            gpus=args.gpus,
            weights_only=args.weights_only,
            jobs=[r.name for r in JOBS],
            benchmarks=list(BENCHES),
        )
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            # Accept both earlier 3B job lists without changing any training settings.
            original = [r.name for r in (*SPECIALISTS, *TWO_TEACHER_RUNS)]
            extended = original + [r.name for r in STUDENT_REVERSE_RUNS]
            if previous not in (design, dict(design, jobs=original), dict(design, jobs=extended)):
                raise ValueError(f"Training design changed in {manifest}. Use a new output directory.")
        write_json(manifest, design)
    for run, path in zip(SPECIALISTS, args.teachers, strict=True):
        if training:
            print(f"Training {run.name} from {BASE} for {args.steps} updates", flush=True)
            train(run, args, overrides(run, args), path, args.root / run.name)
        check_export(path)
    if mode == "teachers":
        return
    if mode in ("probe", "eval"):
        design = json.loads((args.root / "design.json").read_text())
        args.weights_only = design["weights_only"]
        if mode == "probe" and not args.weights_only and design["gpus"] != args.gpus:
            raise ValueError("Use the training GPU count to verify the optimizer shards")
        for run in STUDENTS:
            check_export(export_path(args.root, run.name, args.steps))
    two.study(args, mode, students=STUDENTS, final_eval=final_eval)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=MODES, default="plan")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints", help="Parent of the isolated 3B tree")
    parser.add_argument(
        "--weights-only", action="store_true", help="Save HF weights only. Interrupted jobs start over."
    )
    parser.add_argument("--no-wandb", action="store_true")
    cli = parser.parse_args(argv)
    directory = cli.output.resolve() / "two-teacher-3b"
    if cli.mode == "plan":
        print(f"{BASE} | seed 42 | {directory}")
        for run in JOBS:
            print(f"{run.name}: 150 updates, 32 prompts x 8, GDPO {run.weights}")
        print("Reverse KL pair: student top 16, renormalized. SMOPD mixes probabilities, MOPD routes per rollout.")
        print("16 gradient probes, 12 replays, 9 models x RLLA / API-Bank / BFCL v4 AST. No automatic uploads.")
        return
    if cli.mode == "upload":
        publish(configure(directory, cli.mode, 0, False, False))
        return

    import torch

    gpus = torch.cuda.device_count()
    if gpus not in (2, 4, 8):
        raise SystemExit(f"Expected two, four or eight visible GPUs, detected {gpus}")
    if gpus == 2:
        # Some two-GPU H200 allocations advertise NVLS but fail CUDA multicast binding.
        nvls = os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
        print(f"Two-GPU 3B run: NCCL_NVLS_ENABLE={nvls}", flush=True)
    logging = cli.mode not in ("smoke", "probe") and not cli.no_wandb
    if logging and not os.getenv("WANDB_API_KEY"):
        raise SystemExit("Set WANDB_API_KEY or use --no-wandb")
    args = configure(directory, cli.mode, gpus, logging, cli.weights_only)
    prepare(args.data)
    if cli.mode in ("all", "smoke", "eval"):
        api_bank.tasks(args.data / "api-bank")
    restore(args.models, base_only=BASE)
    check_export(args.base)
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    if cli.mode == "all":
        run_stage(configure(directory, "smoke", gpus, False, True), "smoke")
    run_stage(args, cli.mode)


if __name__ == "__main__":
    main()
