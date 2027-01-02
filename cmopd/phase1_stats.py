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


"""Variance diagnostics on the same frozen responses for all support and routing designs."""

import csv
import gzip
import json
from collections import defaultdict
from statistics import mean

import numpy as np

from .phase1_design import objectives
from .restore import write_json

DRAWS = 128


def samples(prompts):
    """Nested response panels, then nonoverlapping prompt panels at a fixed 64 responses."""
    if prompts not in (2, 32):
        raise ValueError("Expected 32 prompts or a two-prompt smoke test")
    for r in (2, 4, 8):
        indices = np.arange(prompts * 8).reshape(prompts, 8)[:, :r]
        yield "fixed_prompts", r, 0, indices.flatten()
        if prompts == 32:
            for j, part in enumerate(np.split(indices, r // 2)):
                yield "fixed_64", r, j, part.flatten()


def designs(lengths, r, rng):
    """All indices refer to one prompt-major panel. A sign is one teacher for a whole response."""
    n = len(lengths)
    actual = np.arange(n)
    by_length = np.lexsort((rng.random(n), lengths))
    shuffled = actual.copy()
    for band in np.array_split(by_length, min(8, n // 2)):
        shuffled[band] = rng.permutation(band)

    def signs(index, width):
        orders = rng.random((DRAWS, n // width, width)).argsort(-1)
        draws = np.empty((DRAWS, n))
        draws[:, index] = np.where(orders.reshape(DRAWS, n) < width // 2, 1.0, -1.0)
        return draws

    global_draws = signs(actual, n)
    # Fresh random groups on every redraw have the same unconditional law as global balance.
    random_groups = np.take_along_axis(signs(actual, r), rng.random((DRAWS, n)).argsort(1), axis=1)
    return {
        "iid": (None, rng.choice([-1.0, 1.0], size=(DRAWS, n))),
        "global": (actual.reshape(1, n), global_draws),
        "random": (actual.reshape(1, n), random_groups),
        "length": (by_length.reshape(-1, r), signs(by_length, r)),
        "length_matched_shuffle": (shuffled.reshape(-1, r), signs(shuffled, r)),
        "prompt": (actual.reshape(-1, r), signs(actual, r)),
    }


def variance(gram, groups):
    """Exact trace for iid or equal-count assignment within each given group."""
    total = gram.trace()
    if groups is None:
        return total
    r = groups.shape[1]
    means = gram[groups[:, :, None], groups[:, None, :]].sum() / r
    return max(0.0, (total - means) * r / (r - 1))


def diagnostics(g, full, design):
    # Each row is a token-normalized half-difference. Work in rollout space for redraws.
    d = (g[:, 0] - g[:, 1]) * 0.5
    gram = d @ d.T
    ref = g[:, 2].sum(0)
    routed = g[:, :2].mean(1).sum(0)
    global_var = variance(gram, design["global"][0])
    pb_var = variance(gram, design["prompt"][0])
    n, r = len(g), design["prompt"][0].shape[1]
    within = pb_var * (r - 1) / r
    total = global_var * (n - 1) / n

    def square(v):
        return v @ v

    bias = routed - ref
    full_bias = routed - full
    row = dict(
        global_variance=global_var,
        between_share=1 - within / total if total else None,
        threshold=(n // r - 1) / (n - 1),
        reference_sq=square(ref),
        full_reference_sq=square(full),
        matched_bias_sq=square(bias),
        truncation_sq=square(ref - full),
        full_bias_sq=square(full_bias),
    )
    for route, (groups, signs) in design.items():
        v = variance(gram, groups)
        # Measured MSE includes numerical error relative to the independent simultaneous backward.
        mc = (signs * (signs @ gram)).sum(1) + 2 * (signs @ (d @ bias)) + square(bias)
        yield dict(
            row,
            route=route,
            variance=v,
            variance_gap=global_var - v,
            relative_variance=v / square(ref) if square(ref) else None,
            relative_bias=np.sqrt(square(bias) / square(ref)) if square(ref) else None,
            relative_truncation=np.sqrt(square(ref - full) / square(full)) if square(full) else None,
            reduction=1 - v / global_var if global_var else None,
            matched_mse=v + square(bias),
            full_mse=v + square(full_bias),
            measured_mse=max(0.0, mc.mean()),
        )


def analyze(gradients, masses, lengths, blocks, seed, *, direction="both"):
    """Evaluate the selected objectives on one common set of responses."""
    names = objectives(direction)
    n = len(lengths)
    if gradients.shape != (n, len(names), 3, sum(blocks.values())) or masses.shape != (n, len(names), 2):
        raise ValueError("Incomplete probe gradients")
    if not np.isfinite(gradients).all() or not np.isfinite(masses).all() or min(lengths) < 1:
        raise ValueError("Invalid probe tensors")
    sections = {"all": slice(None)}
    offset = 0
    for name, width in blocks.items():
        sections[name] = slice(offset, offset + width)
        offset += width
    rng = np.random.default_rng(seed)
    for panel, r, part, idx in samples(n // 8):
        lens = lengths[idx]
        routes = designs(lens, r, rng)
        token_count = int(lens.sum())
        for j, name in enumerate(names):
            values = gradients[idx, j].astype(float) / token_count
            full = gradients[idx, names.index(name.split("_")[0] + "_full"), 2].sum(0, dtype=float) / token_count
            mass = masses[idx, j].sum(0, dtype=float) / token_count
            for section, s in sections.items():
                if panel == "fixed_64" and section != "all":
                    continue
                for stat in diagnostics(values[:, :, s], full[s], routes):
                    yield dict(
                        panel=panel,
                        responses=r,
                        part=part,
                        objective=name,
                        section=section,
                        tokens=token_count,
                        student_mass=mass[0],
                        teacher_mass=mass[1],
                        **stat,
                    )


def save_report(path, identity, rows, metadata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt") as f:
        json.dump(dict(identity=identity, rows=rows, metadata=metadata), f, allow_nan=False)
    tmp.replace(path)


def read_report(path, identity):
    with gzip.open(path, "rt") as f:
        report = json.load(f)
    expected = (15 if identity["smoke"] else 22) * len(objectives(identity["direction"])) * 6
    if report["identity"] != identity or len(report["rows"]) != expected:
        raise ValueError(f"Mismatched report {path}")
    return report["rows"]


def compare_estimators(root, groups):
    """Compare both gradient estimators at the very same weights, prefixes and token support."""
    fields = [
        "checkpoint",
        "objective",
        "batches",
        "smopd_mse_to_full",
        "pb_mse_to_full",
        "pb_minus_smopd_mse",
        "gap_se",
        "pb_mse_to_matched_smopd",
        "pb_variance",
        "pb_bias_sq",
    ]
    with (root / "pb_vs_smopd.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for key, batches in sorted(groups.items()):
            checkpoint, panel, responses, objective, section, route = key
            if (panel, responses, section, route) != ("fixed_prompts", 8, "all", "prompt"):
                continue
            # Each batch supplies one paired observation, even with multiple sampling repeats.
            gaps = [mean(r["full_mse"] - r["truncation_sq"] for r in group) for group in batches.values()]

            def average(metric, batches=batches):
                return mean(mean(r[metric] for r in group) for group in batches.values())

            writer.writerow(
                dict(
                    checkpoint=checkpoint,
                    objective=objective,
                    batches=len(batches),
                    smopd_mse_to_full=average("truncation_sq"),
                    pb_mse_to_full=average("full_mse"),
                    pb_minus_smopd_mse=mean(gaps),
                    gap_se=np.std(gaps, ddof=1) / np.sqrt(len(gaps)) if len(gaps) > 1 else None,
                    pb_mse_to_matched_smopd=average("matched_mse"),
                    pb_variance=average("variance"),
                    pb_bias_sq=average("matched_bias_sq"),
                )
            )


def consolidate(root, tasks):
    """Keep all panels and repeats. Average within prompt batch before reporting uncertainty."""
    keys = ("student", "panel", "responses", "objective", "section", "route")
    metrics = (
        "variance",
        "relative_variance",
        "relative_bias",
        "relative_truncation",
        "global_variance",
        "reduction",
        "measured_mse",
        "matched_mse",
        "full_mse",
        "matched_bias_sq",
        "truncation_sq",
        "full_bias_sq",
        "reference_sq",
        "full_reference_sq",
        "student_mass",
        "teacher_mass",
        "between_share",
    )
    groups = defaultdict(lambda: defaultdict(list))
    tmp = root / "measurements.tmp"
    with gzip.open(tmp, "wt", newline="") as stream:
        writer = None
        for path, identity in tasks:
            for stat in read_report(path, identity):
                row = dict(**identity, **stat)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                groups[tuple(row[k] for k in keys)][row["batch"]].append(stat)
    tmp.replace(root / "measurements.csv.gz")
    with (root / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*keys, "batches", *metrics, "gap", "gap_se"])
        writer.writeheader()
        for key, batches in sorted(groups.items()):

            def means(metric, batches=batches):
                return [
                    mean(v) for group in batches.values() if (v := [x[metric] for x in group if x[metric] is not None])
                ]

            stats = {m: mean(v) if (v := means(m)) else None for m in metrics}
            gaps = [mean(x["global_variance"] - x["variance"] for x in group) for group in batches.values()]
            writer.writerow(
                dict(
                    zip(keys, key, strict=True),
                    batches=len(batches),
                    **stats,
                    gap=mean(gaps),
                    gap_se=np.std(gaps, ddof=1) / np.sqrt(len(gaps)) if len(gaps) > 1 else None,
                )
            )
    compare_estimators(root, groups)
    # Both experiments reuse full KL and student top-16 in each checkpoint's training direction.
    core = set(objectives(core=True))
    counts = {"a": 0, "b": 0}
    for experiment in counts:
        with (
            (root / "summary.csv").open(newline="") as source,
            (root / f"experiment_{experiment}.csv").open("w", newline="") as target,
        ):
            reader = csv.DictReader(source)
            writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                include = row["objective"] in core if experiment == "a" else row["route"] == "prompt"
                if include:
                    writer.writerow(row)
                    counts[experiment] += 1
    write_json(root / "completed.json", dict(reports=len(tasks), summary_rows=len(groups), experiment_rows=counts))
