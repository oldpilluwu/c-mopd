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

"""Compare fixed-rollout OPD gradients on eight GPUs without updating the student."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .distill import LocalTeachers
from .experiments import BOTH, EXPERIMENTS, FUSION_RUNS, assignment
from .run import ROOT, prepare, teacher_paths
from .variance import routing_variance


def compare(gradients, seed, draws=(1, 2, 8, 32, 128, 512)):
    """Rows are rollouts, columns are accuracy, format, simultaneous, all at fixed prefixes."""
    g = gradients.double().flatten(2)
    reference = g[:, BOTH].sum(0)
    norm = reference.norm()
    if norm == 0:
        raise ValueError("Zero simultaneous gradient: relative error is undefined")
    rows = []
    partner_mean = (g[:, 0] + g[:, 1]).sum(0) / 2
    bias = ((partner_mean - reference).norm() / norm).item()
    for name in ("rollout_balanced", "random_step", "alternating_step"):
        counts = torch.zeros(len(g), dtype=torch.float64)
        for i in range(max(draws)):
            counts += torch.tensor(assignment(name, len(g), i, seed))
            if i + 1 in draws:
                fraction = counts[:, None] / (i + 1)
                estimate = (g[:, 0] + fraction * (g[:, 1] - g[:, 0])).sum(0)
                rows.append(
                    {
                        "schedule": name,
                        "draws": i + 1,
                        "equal_weight_relative_gap": bias,
                        "relative_error": ((estimate - reference).norm() / norm).item(),
                        "cosine": F.cosine_similarity(estimate, reference, dim=0).item(),
                    }
                )
    return rows


def probe(student, teachers, ids, response_length, parameter):
    # Each rollout contributes a SUM over tokens. The shared global token denominator
    # cancels from the cosine and relative errors, including for unequal lengths.
    mask = torch.ones(response_length, dtype=torch.long, device=ids.device)
    inputs = torch.nested.nested_tensor([ids], layout=torch.jagged, device=ids.device)
    masks = torch.nested.nested_tensor([mask], layout=torch.jagged, device=ids.device)
    with torch.enable_grad():
        logits = student(ids[None], use_cache=False).logits[0]
        estimates = []
        for route in (0, 1, BOTH):
            loss = teachers.loss_sum(logits, inputs, masks, torch.tensor([route]))
            grad = torch.autograd.grad(loss, parameter, retain_graph=route != BOTH)[0]
            estimates.append(grad.detach().float())
    return torch.stack(estimates)


def sample(student, tokenizer, messages, device, seed, smoke):
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(device)
    torch.manual_seed(seed)
    with torch.no_grad():
        ids = student.generate(
            **prompt, do_sample=True, top_p=1.0, top_k=0, temperature=1.0, max_new_tokens=128 if smoke else 1024
        )[0]
    return ids, len(ids) - prompt.input_ids.size(1)


def variance_report(student, tokenizer, teachers, prompts, parameter, device, args, root):
    """Compute exact moments for each group of eight and the combined batch."""
    rank = dist.get_rank()
    source = args.seed if args.teacher_seed is None else args.teacher_seed
    report = {
        "seed": args.seed,
        "teacher_seed": source,
        "objective": teachers.experiment.name,
        "parameter": "model.norm.weight",
        "prompts": [],
    }
    batches = []
    total = 0
    for offset in range(args.prompt_count):
        index = args.prompt_index + offset
        ids, length = sample(
            student, tokenizer, prompts[index].as_py(), device, args.seed + rank + 8 * offset, args.smoke
        )
        local = probe(student, teachers, ids, length, parameter)
        gathered = [torch.empty_like(local) for _ in range(8)]
        dist.all_gather(gathered, local)
        tokens = torch.tensor(length, device=device)
        dist.all_reduce(tokens)
        if rank == 0:
            g = torch.stack(gathered).cpu()
            batches.append(g)
            total += tokens.item()
            report["prompts"].append({"index": index, **routing_variance(g, tokens.item())})
            print(f"Finished prompt {index}", flush=True)
    if rank == 0:
        report["batch"] = routing_variance(torch.cat(batches), total)
        root.mkdir(parents=True, exist_ok=True)
        file = root / f"variance_prompt_{args.prompt_index}_count_{args.prompt_count}_teachers_{source}.json"
        file.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(file, json.dumps(report["batch"], indent=2), flush=True)
        if args.wandb:
            import wandb

            with wandb.init(
                project=os.getenv("WANDB_PROJECT", "cmopd"),
                group=f"variance-seed-{args.seed}",
                name=file.stem,
                config={"teacher_seed": source, "seed": args.seed, "smoke": args.smoke},
            ) as run:
                batch = report["batch"]
                metrics = {
                    f"{schedule}/{name}": value
                    for schedule in ("smopd", "rollout_balanced", "random_step")
                    for name, value in batch[schedule].items()
                }
                phases = batch["alternating_step"]
                metrics["alternating_step/phase_dispersion_trace"] = phases["phase_dispersion_trace"]
                metrics["alternating_step/cycle_relative_mse"] = phases["cycle_average"]["relative_mse"]
                run.log(metrics)
                run.save(str(file.resolve()), base_path=str(root.resolve()), policy="now")


def main():
    import pyarrow.parquet as pq
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher-seed", type=int, help="Load specialists from this seed instead of the probe seed")
    parser.add_argument("--prompt-index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "checkpoints/cmopd")
    parser.add_argument("--data", type=Path, default=ROOT / "data/rlla_4k")
    parser.add_argument("--smoke", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fusion", action="store_true", help="Include all four fusion variants in a separate report")
    mode.add_argument("--variance", action="store_true", help="Full forward KL routing variance on frozen responses")
    parser.add_argument("--prompt-count", type=int, default=1, help="Consecutive prompts per variance batch")
    parser.add_argument("--wandb", action="store_true", help="Back up the variance JSON to W&B")
    args = parser.parse_args()
    if args.prompt_count < 1 or args.prompt_index < 0:
        parser.error("Use a nonnegative prompt index and positive prompt count")
    if not args.variance and (args.prompt_count != 1 or args.wandb):
        parser.error("--prompt-count and --wandb are for --variance")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl")
    try:
        rank = dist.get_rank()
        if dist.get_world_size() != 8:
            raise ValueError("Use torchrun --standalone --nproc-per-node=8")
        if rank == 0:
            prepare(args.data)
        dist.barrier()
        root = args.output / ("smoke" if args.smoke else "study") / f"seed_{args.seed}"
        paths = teacher_paths(root, args.teacher_seed, 2 if args.smoke else 150)
        base = "Qwen/Qwen2.5-1.5B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(base)
        student = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32, attn_implementation="sdpa")
        student = student.eval().requires_grad_(False).to(device)
        parameter = student.model.norm.weight.requires_grad_(True)
        prompts = pq.read_table(args.data / "train.parquet", columns=["prompt"])["prompt"]
        if args.prompt_index + args.prompt_count > len(prompts):
            raise ValueError("Prompt range exceeds the training split")
        teachers = LocalTeachers.load(paths, EXPERIMENTS["smopd_forward_kl_full_vocab"], 256, device)
        if args.variance:
            return variance_report(student, tokenizer, teachers, prompts, parameter, device, args, root)
        ids, length = sample(
            student, tokenizer, prompts[args.prompt_index].as_py(), device, args.seed + rank, args.smoke
        )
        report = []
        objectives = ["smopd_forward_kl_full_vocab", "smopd_forward_kl_top16", "smopd_reverse_kl_top16"]
        if args.fusion:
            objectives.extend(run.name for run in FUSION_RUNS)
        for name in objectives:
            teachers.experiment = EXPERIMENTS[name]
            local = probe(student, teachers, ids, length, parameter)
            gathered = [torch.empty_like(local) for _ in range(8)]
            dist.all_gather(gathered, local)
            if rank == 0:
                for row in compare(torch.stack(gathered).cpu(), args.seed):
                    report.append({"objective": name, **row})
        if rank == 0:
            root.mkdir(parents=True, exist_ok=True)
            suffix = "" if args.teacher_seed in (None, args.seed) else f"_teachers_{args.teacher_seed}"
            prefix = "fusion" if args.fusion else "norm"
            file = root / f"{prefix}_gradient_prompt_{args.prompt_index}{suffix}.json"
            file.write_text(json.dumps(report, indent=2))
            print(file)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
