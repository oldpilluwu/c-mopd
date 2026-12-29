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

"""Frozen, multi-layer gradient measurements. Launch with torchrun, one process per GPU."""

import argparse
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.functional import cosine_similarity

from .diagnose import sample
from .distill import LocalTeachers, divergence, matched_kl
from .experiments import EXPERIMENTS, MATCHED_RUNS
from .restore import write_json
from .variance import prompt_variance, routing_variance

OBJECTIVES = (
    "smopd_forward_kl_full_vocab",
    "smopd_forward_kl_top16",
    "smopd_reverse_kl_top16",
    "smopd_logit_fusion_reverse_kl_top16",
)


def curves(gradients, lengths, seed=42, repeats=32, responses=None):
    """Resample routing, holding every prefix and the global token denominator fixed."""
    total = sum(lengths)
    moments = routing_variance(gradients, total)
    a, b, ref = (gradients.double() / total).unbind(1)
    ref = ref.sum(0)
    bias = ((a + b).sum(0) / 2 - ref).norm().item()
    norm = moments["reference_norm"]
    report = dict(
        reference_norm=norm,
        absolute_bias=bias,
        relative_bias=bias / norm,
        cosine_of_mean=cosine_similarity((a + b).sum(0), ref, dim=0).item(),
        repeats=repeats,
    )
    rng = torch.Generator().manual_seed(seed)
    modes = ("balanced", "iid", "prompt_balanced") if responses else ("balanced", "iid")
    for name in modes:
        extra = {}
        uniforms = torch.rand(repeats, 512, len(a), generator=rng, dtype=torch.float64)
        if name == "prompt_balanced":
            extra = prompt_variance((a - b) / 2, responses)
            variance = extra.pop("variance")
            grouped = uniforms.reshape(repeats, 512, -1, responses)
            routes = (grouped.argsort(-1) < responses // 2).reshape_as(uniforms)
        elif name == "balanced":
            routes = uniforms.argsort(-1) < len(a) // 2
            variance = moments["rollout_balanced"]["variance_trace"]
        else:
            routes = uniforms < 0.5
            variance = (a - b).square().sum().item() / 4
        counts = routes.cumsum(1, dtype=torch.float64)
        shares = (counts[:, 0] @ torch.tensor(lengths, dtype=torch.float64)) / total
        rows = []
        for power in range(10):
            n = 2**power
            estimates = a.sum(0) + (counts[:, n - 1] / n) @ (b - a)
            rmse = (estimates - ref).square().sum(1).mean().sqrt().item()
            predicted = math.sqrt(bias**2 + variance / n)
            rows.append(
                dict(
                    draws=n,
                    rmse=rmse,
                    relative_rmse=rmse / norm,
                    predicted_rmse=predicted,
                    predicted_relative_rmse=predicted / norm,
                    mean_cosine=cosine_similarity(estimates, ref[None], dim=1).mean().item(),
                )
            )
        report[name] = dict(
            variance=variance,
            format_rows_first_draw=routes[:, 0].sum(1).tolist(),
            format_token_shares_first_draw=shares.tolist(),
            curve=rows,
            **extra,
        )
    return report


def blocks(student):
    layers = student.model.layers
    params = {"final": student.model.norm.weight}
    for i in sorted({0, len(layers) // 2, len(layers) - 1}):
        params[f"layer_{i}.input"] = layers[i].input_layernorm.weight
        params[f"layer_{i}.post"] = layers[i].post_attention_layernorm.weight
    return {k: p.requires_grad_(True) for k, p in params.items()}


def measure(student, teachers, ids, length, params, controls=False, matched_runs=MATCHED_RUNS):
    logits = student(ids[None], use_cache=False, logits_to_keep=length + 1).logits[0, -length - 1 : -1]
    with torch.no_grad():
        a, b = [t(ids[None], use_cache=False, logits_to_keep=length + 1).logits[0, -length - 1 : -1] for t in teachers]
        matched = {}
        for run in matched_runs:
            kl, q, p = matched_kl(logits, [a, b], run)
            matched[run.name] = torch.stack([kl.sum(), q.sum(), p.sum()]).cpu()

    def gradient(targets, name):
        objective = divergence(logits, targets, EXPERIMENTS[name]).sum()
        pieces = torch.autograd.grad(objective, tuple(params.values()), retain_graph=True)
        return torch.cat([v.flatten() for v in pieces]).detach().cpu()

    results = {name: torch.stack([gradient(t, name) for t in ([a], [b], [a, b])]) for name in OBJECTIVES}
    checks = {}
    if controls:
        single = results[OBJECTIVES[0]][0]
        for label, targets in (("repeat", [a]), ("identical", [a, a])):
            checks[label] = (gradient(targets, OBJECTIVES[0]) - single).norm().item()
    return results, matched, checks


def draw_curves(out, result):
    """A standalone plot per frozen checkpoint, with common scales across objectives."""
    titles = (
        "Full forward KL",
        "Pooled forward top 16",
        "Reverse top 16 · probability mean",
        "Reverse top 16 · logit mean",
    )
    series = ("relative_rmse", "predicted_relative_rmse")
    maximum = max(row[k] for name in OBJECTIVES for row in result[name]["balanced"]["curve"] for k in series)
    ceiling = max(1e-12, maximum * 1.08)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="700" viewBox="0 0 1080 700">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" fill="#182943" font-size="13">',
        '<text x="44" y="38" font-size="23" font-weight="bold">Balanced routing · relative RMS gradient error</text>',
        '<text x="44" y="66">Assignment draws per average · 32 repetitions per point</text>',
        '<text x="745" y="66" fill="#106c85">● Measured</text>',
        '<text x="880" y="66" fill="#ac511b">– – Predicted</text>',
    ]
    for i, (name, title) in enumerate(zip(OBJECTIVES, titles, strict=True)):
        x, y = 82 + 526 * (i % 2), 145 + 290 * (i // 2)
        rows = result[name]["balanced"]["curve"]
        svg.append(f'<text x="{x}" y="{y - 25}" font-weight="bold" font-size="16">{title}</text>')
        for j in range(5):
            pos = y + 45 * j
            tick = ceiling * (4 - j) / 4
            svg.append(f'<path d="M{x},{pos}h414" stroke="#dae4ec"/>')
            svg.append(f'<text x="{x - 8}" y="{pos + 4}" text-anchor="end">{tick:.2g}</text>')
        for key, color, dash in zip(series, ("#106c85", "#ac511b"), ("none", "6 4"), strict=True):
            points = []
            for j, row in enumerate(rows):
                px, py = x + 46 * j, y + 180 * (1 - row[key] / ceiling)
                points.append(f"{px},{py:.2f}")
                if key == "relative_rmse":
                    svg.append(f'<circle cx="{px}" cy="{py}" r="4" fill="{color}"/>')
                    svg.append(f'<text x="{px}" y="{y + 203}" text-anchor="middle">{row["draws"]}</text>')
            svg.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2" stroke-dasharray="{dash}" '
                f'points="{" ".join(points)}"/>'
            )
        label = (
            f"One draw {rows[0]['relative_rmse']:.3g}   ·   Direct relative bias {result[name]['relative_bias']:.3g}"
        )
        svg.append(f'<text x="{x}" y="{y + 229}">{label}</text>')
    (out / "balanced.svg").write_text("\n".join([*svg, "</g></svg>"]))


def probe_jobs(rank, world, prompt_count):
    """Keep the original eight seeds per prompt regardless of device count."""
    if world not in (2, 4, 8):
        raise ValueError("Expected two, four or eight ranks")
    for slot in range(rank, prompt_count * 8, world):
        yield slot // 8, 42 + slot


def summarize(out, world, prompt_count):
    rows = []
    for rank in range(world):
        rows.extend(torch.load(out / f"rank_{rank}.pt", map_location="cpu", weights_only=True))
    rows.sort(key=lambda r: r["seed"])
    if [(r["prompt_index"], r["seed"]) for r in rows] != [(i // 8, 42 + i) for i in range(prompt_count * 8)]:
        raise RuntimeError("Missing or duplicate probe rollouts")
    lengths = [r["response_length"] for r in rows]
    result = dict(
        prompts=prompt_count,
        rollouts=len(rows),
        response_tokens=sum(lengths),
        blocks=rows[0]["blocks"],
        controls=[r["checks"] for r in rows if r["checks"]],
    )
    for name in OBJECTIVES:
        result[name] = curves(torch.stack([r["gradients"][name] for r in rows]), lengths, responses=8)
    for name in rows[0]["matched"]:
        values = torch.stack([r["matched"][name] for r in rows]).double().sum(0) / sum(lengths)
        result[name] = dict(zip(("kl", "teacher_mass", "student_mass"), values.tolist(), strict=True))
    draw_curves(out, result)
    write_json(out / "report.json", result)


def main():
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("student", "models", "data", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--teachers", nargs=2, type=Path, metavar=("ACCURACY", "FORMAT"))
    parser.add_argument("--matched-runs", nargs="*", choices=[r.name for r in MATCHED_RUNS])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    matched_runs = [r for r in MATCHED_RUNS if args.matched_runs is None or r.name in args.matched_runs]
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank = dist.get_rank()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.models / "base", local_files_only=True)
    student = (
        AutoModelForCausalLM.from_pretrained(
            args.student, dtype=torch.float32, local_files_only=True, attn_implementation="sdpa"
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    params = blocks(student)
    teachers = LocalTeachers.load(
        args.teachers or [args.models / "accuracy", args.models / "format"], EXPERIMENTS[OBJECTIVES[0]], 256, device
    )
    prompts = pq.read_table(args.data / "train.parquet", columns=["prompt"])["prompt"]
    rows = []
    world = dist.get_world_size()
    prompt_count = 1 if args.smoke else 32
    for index, seed in probe_jobs(rank, world, prompt_count):
        ids, length = sample(student, tokenizer, prompts[index].as_py(), device, seed, args.smoke)
        grads, matched, checks = measure(
            student, teachers.models, ids, length, params, controls=index == 0, matched_runs=matched_runs
        )
        rows.append(
            dict(
                prompt_index=index,
                seed=seed,
                ids=ids.cpu(),
                response_length=length,
                response_mask=torch.ones(length, dtype=torch.bool),
                gradients=grads,
                matched=matched,
                blocks={k: p.numel() for k, p in params.items()},
                checks=checks,
            )
        )
    torch.save(rows, args.out / f"rank_{rank}.pt")
    dist.barrier()
    dist.destroy_process_group()
    if rank == 0:
        summarize(args.out, world, prompt_count)


if __name__ == "__main__":
    main()
