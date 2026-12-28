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

"""Join the extension with previous scores on the pod. All table values are fractions."""

import csv

import numpy as np

from . import scale_compare
from .experiments import LOGIT_REVERSE, STUDENT_REVERSE_RUNS, TWO_TEACHER_RUNS

METRICS = (("rlla", "joint"), ("bfcl-v4", "ast"), ("api-bank", "exact"), ("api-bank", "single_exact"))
PROB, ROUTED = (r.name for r in STUDENT_REVERSE_RUNS)
CONTRASTS = (
    (scale_compare.ROUTED, scale_compare.FULL),
    (ROUTED, PROB),
    (ROUTED, LOGIT_REVERSE.name),
    (LOGIT_REVERSE.name, PROB),
)


def inputs(parent, jobs, benchmark):
    """The original pod has 1.5B generalization evaluations but may lack the original RLLA study."""
    for size, seed, runs in jobs:
        for run in runs:
            yield (size, seed, run.name), parent / f"extension/{size}/study/seed_{seed}"
    for size, runs in (("3b", (*TWO_TEACHER_RUNS[:4], *STUDENT_REVERSE_RUNS)), ("1.5b", TWO_TEACHER_RUNS[:4])):
        if size == "3b":
            root = parent / "two-teacher-3b/study/seed_42"
        elif benchmark == "rlla":
            root = parent / "two-teacher/study/seed_42"
        else:
            root = parent / "benchmarks/study/both"
        for run in runs:
            if (root / "eval" / run.name / benchmark / "scores.json").is_file():
                yield (size, 42, run.name), root
            else:
                print(f"Skipping unavailable prior result: {root} {run.name} {benchmark}", flush=True)


def summarize(parent, jobs, repeats=2000):
    scores, gaps, scaling, seeds = [], [], [], []
    for bench, field in METRICS:
        sources = dict(inputs(parent, jobs, bench))
        data = [scale_compare.load(root, key[2], bench, field) for key, root in sources.items()]
        means, draws = scale_compare.resample(data, bench, repeats)
        for i, stat in enumerate(scale_compare.STATS):
            metric = f"{bench}/{field}/{stat}"
            results = {}
            for j, (size, seed, model) in enumerate(sources):
                value = means[j, i]
                scores.append(dict(metric=metric, size=size, seed=seed, model=model, score=value))
                results.setdefault((size, seed), {})[model] = (value, draws[:, j, i])
            for first, second in CONTRASTS:
                name = f"{first}_minus_{second}"
                for (size, seed), row in results.items():
                    if first in row and second in row:
                        a, b = row[first], row[second]
                        row[name] = (a[0] - b[0], a[1] - b[1])
                        gap, boot = row[name]
                        lo, hi = np.quantile(boot, [0.025, 0.975])
                        gaps.append(
                            dict(
                                metric=metric,
                                size=size,
                                seed=seed,
                                contrast=name,
                                gap=gap,
                                absolute_gap=abs(gap),
                                low95=lo,
                                high95=hi,
                            )
                        )
                small, large = results["1.5b", 42], results["3b", 42]
                if name in small and name in large:
                    a, b = small[name], large[name]
                    lo, hi = np.quantile(b[1] - a[1], [0.025, 0.975])
                    scaling.append(
                        dict(
                            metric=metric,
                            contrast=name,
                            gap_1_5b=a[0],
                            gap_3b=b[0],
                            change=b[0] - a[0],
                            low95=lo,
                            high95=hi,
                        )
                    )
            start, repeat = results["3b", 42], results["3b", 43]
            for name in sorted(start.keys() & repeat.keys()):
                a, b = start[name][0], repeat[name][0]
                seeds.append(
                    dict(
                        metric=metric,
                        model_or_contrast=name,
                        seed_42=a,
                        seed_43=b,
                        mean=(a + b) / 2,
                        sample_std=np.std([a, b], ddof=1),
                    )
                )
    for name, rows in (("scores", scores), ("paired", gaps), ("scaling", scaling), ("seeds_3b", seeds)):
        with (parent / "extension" / f"{name}.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
