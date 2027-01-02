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

"""Evaluate the eight saved models directly from the Hub, or rescore saved BFCL responses offline."""

import argparse
import csv
import json
import os
from pathlib import Path

from . import api_bank
from .evaluate import collect, paired, prompts, score_rows
from .experiments import LOGIT_REVERSE, PROMPT_RUNS, STUDENT_REVERSE_RUNS, TWO_TEACHER_RUNS
from .restore import restore, write_json
from .run import ROOT
from .two import evaluate, publish_metrics

BENCHMARKS = ("api-bank", "bfcl-v4")


def rescore(source, dest):
    """Re-use the original four-category prompts. Never overwrite the old scores."""
    source = source.resolve()
    dest = dest.resolve()
    if source == dest or source in dest.parents or dest in source.parents:
        raise ValueError("Use separate input and output trees")
    tasks = prompts(None, "bfcl", False)
    names = []
    for file in sorted(source.glob("*/bfcl/scores.json")):
        name = file.parents[1].name
        folder = dest / "eval" / name / "bfcl"
        folder.mkdir(parents=True, exist_ok=True)
        rows = json.loads(file.read_text())
        if len(rows) != len(tasks):
            raise ValueError(f"Expected the full 1,000-item subset in {file}")
        raw = folder / "generations.jsonl"
        with raw.open("w") as stream:
            for row in rows:
                row.pop("scores", None)
                stream.write(json.dumps(row) + "\n")
        score_rows(folder, "bfcl", tasks, raw)
        names.append(name)
    if not names:
        raise ValueError(f"No */bfcl/scores.json under {source}")
    return names


def summary(args, names, benches, *, contrasts=None):
    """Keep BFCL's weighted AST summary separate from prompt-level micro averages."""
    results = {}
    groups = {}
    for name in names:
        folder = args.root / "eval" / name
        metrics = {}
        groups[name] = {}
        for bench in benches:
            directory = folder / bench
            metrics.update(json.loads((directory / "metrics.json").read_text()))
            groups[name].update(collect(json.loads((directory / "scores.json").read_text())))
        publish_metrics(args, folder, metrics)
        results[name] = metrics
    with (args.root / "comparison.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", *names])
        for key in sorted(results[names[0]]):
            writer.writerow([key, *[results[n][key] for n in names]])
    control, full, routed, fwd, rev = [r.name for r in TWO_TEACHER_RUNS]
    student_sim, student_routed = [r.name for r in STUDENT_REVERSE_RUNS]
    default_contrasts = [
        (PROMPT_RUNS[1].name, PROMPT_RUNS[0].name),
        (routed, full),
        (rev, fwd),
        (full, control),
        (routed, control),
        (fwd, control),
        (rev, control),
        (rev, "format"),
        (student_routed, student_sim),
        (student_routed, LOGIT_REVERSE.name),
        (LOGIT_REVERSE.name, student_sim),
        (LOGIT_REVERSE.name, control),
        (student_sim, control),
        (student_routed, control),
    ]
    if contrasts is None:
        contrasts = default_contrasts
    write_json(
        args.root / "paired.json",
        {f"{a}_minus_{b}": paired(groups[a], groups[b]) for a, b in contrasts if a in names and b in names},
    )
    print(f"Results in {args.root}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "rescore", "prepare"])
    parser.add_argument(
        "--output", type=Path, default=Path(os.getenv("CMOPD_BENCH_OUTPUT", ROOT / "checkpoints/benchmarks"))
    )
    parser.add_argument("--benchmark", choices=BENCHMARKS)
    parser.add_argument("--from-eval", type=Path, help="Input eval/ folder for offline rescoring")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args(argv)
    directory = args.output.resolve()
    args.wandb = args.mode == "run" and not args.no_wandb
    args.data = directory / "data"
    if args.mode == "rescore":
        if not args.from_eval or args.smoke or args.benchmark:
            parser.error("rescore requires --from-eval and uses the complete original BFCL subset")
        args.root = directory / "bfcl-rescored"
        names = rescore(args.from_eval, args.root)
        summary(args, names, ["bfcl"])
        return
    benches = [args.benchmark] if args.benchmark else BENCHMARKS
    if "api-bank" in benches:
        api_bank.tasks(args.data / "api-bank")
    if args.mode == "prepare":
        for bench in benches:
            print(bench, len(prompts(args.data, bench, False)), "prompts")
        return
    import torch

    args.gpus = torch.cuda.device_count()
    if not args.gpus:
        raise SystemExit("No visible CUDA devices")
    if args.wandb and not os.getenv("WANDB_API_KEY"):
        raise SystemExit("Set WANDB_API_KEY or use --no-wandb")
    args.seed = 42
    split = "smoke" if args.smoke else "study"
    args.group = f"benchmarks-{split}-{args.benchmark or 'both'}-seed-42"
    args.root = directory / split / (args.benchmark or "both")
    models = restore(directory / "models", students=True)
    args.base = models["base"]
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    evaluate(args, models, benches)
    summary(args, list(models), benches)


if __name__ == "__main__":
    main()
