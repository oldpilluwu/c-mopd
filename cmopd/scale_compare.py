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

"""Paired changes in the MOPD minus SMOPD gap between two model sizes."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from . import api_bank, bfcl
from .experiments import TWO_TEACHER_RUNS

FULL, ROUTED = [run.name for run in TWO_TEACHER_RUNS[1:3]]
STATS = ("greedy", "avg@8", "pass@8")


def load(folder, model, benchmark, field):
    path = folder / "eval" / model / benchmark / "scores.json"
    items = {}
    for row in json.loads(path.read_text()):
        key = row["id"]
        if key in items or row["benchmark"] != benchmark or len(row["scores"]) != 9:
            raise ValueError(f"Duplicate or malformed row {key} in {path}")
        category = row["category"]
        if benchmark == "rlla" and category != "call":
            continue
        greedy, *samples = [s[field] for s in row["scores"]]
        items[key] = (category, row["first_sample_seed"], [greedy, sum(samples) / 8, any(samples)])
    expected = {
        "api-bank": {level: count for level, (count, _) in api_bank.LEVELS.items()},
        "bfcl-v4": bfcl.COUNTS,
        "rlla": {"call": 71},
    }
    if Counter(v[0] for v in items.values()) != expected[benchmark]:
        raise ValueError(f"Incomplete study or wrong benchmark in {path}")
    return items


def resample(data, benchmark, repeats):
    """Pair all methods and seeds by item, preserving benchmark category weights."""
    keys = sorted(data[0])
    if any(d.keys() != data[0].keys() or any(d[k][:2] != data[0][k][:2] for k in keys) for d in data[1:]):
        raise ValueError("Prompt IDs, categories or sampling seeds differ")
    categories = np.array([data[0][key][0] for key in keys])
    scores = np.array([[d[key][2] for d in data] for key in keys], dtype=float)
    rng = np.random.default_rng(42)
    means = np.zeros((len(data), len(STATS)))
    draws = np.zeros((repeats, *means.shape))
    for category in sorted(set(categories)):
        block = scores[categories == category]
        weight = bfcl.category_weight(category) if benchmark == "bfcl-v4" else len(block) / len(keys)
        means += weight * block.mean(axis=0)
        for start in range(0, repeats, 100):
            part = draws[start : start + 100]
            ids = rng.integers(len(block), size=(len(part), len(block)))
            part += weight * block[ids].mean(axis=1)
    return means, draws


def compare(small, large, benchmark, field, repeats=2000):
    """Resample the same prompts for all four model outputs, preserving category sizes."""
    data = [load(folder, model, benchmark, field) for folder in (small, large) for model in (FULL, ROUTED)]
    means, samples = resample(data, benchmark, repeats)
    draws = (samples[:, 3] - samples[:, 2]) - (samples[:, 1] - samples[:, 0])
    lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
    for i, stat in enumerate(STATS):
        sm1, mo1, sm3, mo3 = means[:, i]
        yield dict(
            metric=f"{benchmark}/{field}/{stat}",
            prompts=len(data[0]),
            smopd_1_5b=sm1,
            mopd_1_5b=mo1,
            gap_1_5b=mo1 - sm1,
            smopd_3b=sm3,
            mopd_3b=mo3,
            gap_3b=mo3 - sm3,
            gap_change=(mo3 - sm3) - (mo1 - sm1),
            low95=lo[i],
            high95=hi[i],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("small", type=Path, help="1.5B study/both folder")
    parser.add_argument("large", type=Path, help="3B study/seed_42 folder")
    parser.add_argument("--rlla", type=Path, help="Optional original 1.5B seed_42 folder")
    args = parser.parse_args()
    if args.small.resolve() == args.large.resolve():
        parser.error("Provide two different study directories")
    rows = []
    for bench, field in [("api-bank", "exact"), ("api-bank", "single_exact"), ("bfcl-v4", "ast")]:
        rows.extend(compare(args.small, args.large, bench, field))
    if args.rlla:
        rows.extend(compare(args.rlla, args.large, "rlla", "joint"))
    dest = args.large / "scaling.csv"
    with dest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(dest)


if __name__ == "__main__":
    main()
