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

"""Two-size PB-MOPD study with frozen seed-42 teachers and sequential evaluations."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import tarfile
from pathlib import Path

from . import api_bank, extend, scale
from .experiments import LOGIT_REVERSE, PROMPT_RUNS
from .restore import BASE
from .run import ROOT, prepare

# Exact source commits recorded by the original extension, including both Qwen bases.
SOURCES = {
    "1.5b": {
        "base": (BASE, "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
        "accuracy": ("oldpilluwu/c-mopd-teacher-accuracy-seed-42", "51acab4e7b4474c1cea4f050c5cc078cf49eb898"),
        "format": ("oldpilluwu/c-mopd-teacher-format-seed-42", "529877ddaca73fa33302f27ef94168aece34b4eb"),
    },
    "3b": {
        "base": (scale.BASE, "aa8e72537993ba99e69dfaafa59ed015b17504d1"),
        "accuracy": ("oldpilluwu/c-mopd-3b-teacher-accuracy-seed-42", "3b40a2b743cc5427477a9f074baf2ec780ff93c3"),
        "format": ("oldpilluwu/c-mopd-3b-teacher-format-seed-42", "147ccdd166d314155a1aed9ae3ea43cc08d4dbc2"),
    },
}
JOBS = tuple((size, seed, PROMPT_RUNS) for size in SOURCES for seed in (42, 43))


def tensor_archive(root, size, seed, gpus):
    """Back up the raw data separately for each finished size/seed, before starting the next."""
    dest = root.parents[3] / f"pb-{size}-seed-{seed}-tensors.tar"
    digest = dest.with_suffix(".tar.sha256")
    if dest.is_file() and digest.is_file():
        with dest.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() == digest.read_text().split(" ")[0]:
                return
    folders = [root / "probes/base_0"]
    for run in PROMPT_RUNS:
        folders.extend(root / "probes" / f"{run.name}_{step}" for step in (50, 100, 150))
        folders.extend(root / run.name / f"replay/step_{step}" for step in (0, 50, 100))
    temp = dest.with_suffix(".tar.tmp")
    with tarfile.open(temp, "w") as tar:
        for folder in folders:
            for rank in range(gpus):
                path = folder / f"rank_{rank}.pt"
                if not path.is_file() or path.is_symlink() or not path.stat().st_size:
                    raise RuntimeError(f"Missing tensor file {path}")
                tar.add(path, arcname=path.relative_to(dest.parent), recursive=False)
    temp.replace(dest)
    with dest.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    temp.write_text(f"{sha}  {dest.name}\n")
    temp.replace(digest)
    print(f"Raw gradients and replay inputs ready: {dest}", flush=True)


def summarize(directory, completed):
    """Save per-seed scores, variance predictions and same-batch optimizer comparisons."""
    scores, probes, replays = [], [], []
    for size, seed, runs in completed:
        root = directory / size / f"study/seed_{seed}"
        with (root / "comparison.csv").open() as stream:
            for row in csv.DictReader(stream):
                for run in runs:
                    scores.append([size, seed, run.name, row["metric"], row[run.name]])
        checkpoints = ["base_0"]
        for run in runs:
            checkpoints.extend(f"{run.name}_{step}" for step in (50, 100, 150))
            for step in (0, 50, 100):
                report = json.loads((root / run.name / f"replay/step_{step}/comparison.json").read_text())
                for kind, entry in (("rollout_balanced", report), ("prompt_balanced", report["prompt_balanced"])):
                    for draw, stats in (
                        ("single", entry["single"]),
                        ("complement", entry["complement"]),
                        ("pair", entry),
                    ):
                        gaps = [stats[key]["relative_gap"] for key in ("raw", "clipped", "adamw_delta")]
                        replays.append([size, seed, run.name, step, kind, draw, *gaps])
        for checkpoint in checkpoints:
            report = json.loads((root / f"probes/{checkpoint}/report.json").read_text())
            for target in ("smopd_forward_kl_full_vocab", LOGIT_REVERSE.name):
                obj = report[target]
                pb = obj["prompt_balanced"]
                probes.append(
                    [
                        size,
                        seed,
                        checkpoint,
                        target,
                        obj["balanced"]["variance"],
                        pb["variance"],
                        pb["between_share"],
                        pb["threshold"],
                        pb["reduction"],
                    ]
                )
    for name, fields, rows in (
        ("scores", "size seed model metric score", scores),
        (
            "variance",
            "size seed checkpoint target global_variance prompt_variance between_share threshold reduction",
            probes,
        ),
        ("replays", "size seed model step routing draw raw_gap clipped_gap adamw_gap", replays),
    ):
        with (directory / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(fields.split())
            writer.writerows(rows)


def study(directory, smoke_only, logging):
    import torch

    gpus = torch.cuda.device_count()
    if gpus != 2:
        raise SystemExit(f"Select exactly two visible GPUs for this study, detected {gpus}")
    os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
    if logging and not os.getenv("WANDB_API_KEY"):
        raise SystemExit("Set WANDB_API_KEY or pass --no-wandb")
    teachers = {
        size: extend.restore_models(directory.parent, directory, size, False, refs=refs)
        for size, refs in SOURCES.items()
    }
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    prepare(directory / "data")
    api_bank.tasks(directory / "data/api-bank")

    def stage(size, seed, runs, smoke=False):
        args = extend.configure(directory, size, seed, gpus, logging, smoke)
        args.group = f"pb-{size}-{'smoke' if smoke else 'study'}-seed-{seed}"
        args.teachers = teachers[size]
        extend.run_stage(args, runs, sequential=True)
        return args.root

    # Exercise both objectives before any 150-update training run.
    for size, run in zip(SOURCES, PROMPT_RUNS, strict=True):
        stage(size, 42, [run], smoke=True)
    if smoke_only:
        return
    for index, (size, seed, runs) in enumerate(JOBS, 1):
        root = stage(size, seed, runs)
        completed = JOBS[:index]
        summarize(directory, completed)
        extend.archive(directory, completed)
        tensor_archive(root, size, seed, gpus)
    print(f"Completed all 8 PB-MOPD runs. Results in {directory}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "smoke", "all"), nargs="?", default="plan")
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument(
        "--public-backup", action="store_true", help="Publish PB student checkpoints and results on the Hub"
    )
    cli = parser.parse_args(argv)
    if cli.public_backup and cli.mode != "all":
        parser.error("--public-backup requires all")
    directory = cli.output.resolve() / "pb"
    if cli.mode == "plan":
        print(f"Two GPUs | two smoke checks | fixed seed-42 teachers | {directory}")
        for size, seed, runs in JOBS:
            for run in runs:
                print(f"{size} seed {seed}: {run.name}")
        print("8 students x 150 updates | 32 prompts x (4 + 4) | 28 probes | 24 replays | 24 evaluations")
        return
    if cli.public_backup:
        directory = directory.with_name("pb-spot")
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".study.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"PB-MOPD is already running in {directory}") from None
        if cli.public_backup:
            from . import spot

            spot.study(directory, not cli.no_wandb)
        else:
            study(directory, cli.mode == "smoke", cli.mode == "all" and not cli.no_wandb)


if __name__ == "__main__":
    main()
