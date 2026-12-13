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
    parser.add_argument("--fusion", action="store_true", help="Include all four fusion variants in a separate report")
    args = parser.parse_args()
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
        messages = pq.read_table(args.data / "train.parquet", columns=["prompt"])["prompt"][args.prompt_index].as_py()
        prompt = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(device)
        torch.manual_seed(args.seed + rank)
        with torch.no_grad():
            ids = student.generate(
                **prompt,
                do_sample=True,
                top_p=1.0,
                top_k=0,
                temperature=1.0,
                max_new_tokens=128 if args.smoke else 1024,
            )[0]
        length = len(ids) - prompt.input_ids.size(1)
        teachers = LocalTeachers.load(paths, EXPERIMENTS["smopd_forward_kl_full_vocab"], 256, device)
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
