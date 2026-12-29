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

"""Compare complementary teacher assignments on the same pre-update FSDP batch."""

from pathlib import Path

import torch
import torch.distributed as dist

from .experiments import assignment
from .restore import write_json


def adamw_delta(param, grad, state, group):
    """Virtual parameter delta for standard AdamW. Never write to optimizer state."""
    if group.get("amsgrad") or group.get("maximize"):
        raise ValueError("Replay requires standard AdamW")
    beta1, beta2 = group["betas"]
    step = int(state.get("step", 0)) + 1
    first = grad * (1 - beta1)
    second = grad.square() * (1 - beta2)
    if state:
        first.add_(state["exp_avg"], alpha=beta1)
        second.add_(state["exp_avg_sq"], alpha=beta2)
    denom = (second / (1 - beta2**step)).sqrt_().add_(group["eps"])
    return -group["lr"] * (first / (1 - beta1**step) / denom + group["weight_decay"] * param)


def comparison(reference, pair):
    # Each row sums over all local parameter shards before reduction.
    return torch.stack(
        [reference.norm().square(), (pair - reference).norm().square(), pair.norm().square(), (pair * reference).sum()]
    ).double()


def report(values):
    ref_sq, diff_sq, pair_sq, dot = values.tolist()
    return dict(
        reference_norm=ref_sq**0.5,
        absolute_gap=diff_sq**0.5,
        relative_gap=(diff_sq / ref_sq) ** 0.5 if ref_sq else None,
        cosine=dot / (ref_sq * pair_sq) ** 0.5 if ref_sq * pair_sq else None,
    )


@torch.no_grad()
def compare_shards(optimizer, params, grads, clip, group, *, individual=False):
    norms = torch.stack([torch.stack([g.norm() for g in row]).norm().double().square() for row in grads])
    dist.all_reduce(norms, group=group)
    norms.sqrt_()
    scales = (clip / (norms + 1e-6)).clamp_max(1).tolist()
    totals = norms.new_zeros((3 if individual else 1, 3, 4))
    for (p, config), pieces in zip(params, zip(*grads, strict=True), strict=True):
        clipped = [g * factor for g, factor in zip(pieces, scales, strict=True)]
        deltas = [adamw_delta(p, g, optimizer.state.get(p, {}), config) for g in clipped]
        for i, (ref, a, b) in enumerate((pieces, clipped, deltas)):
            totals[0, i] += comparison(ref, (a + b) * 0.5)
            if individual:
                totals[1, i] += comparison(ref, a)
                totals[2, i] += comparison(ref, b)
    dist.all_reduce(totals, group=group)

    def summary(row):
        return dict(raw=report(row[0]), clipped=report(row[1]), adamw_delta=report(row[2]))

    result = dict(gradient_norms=norms.tolist(), clip_scales=scales, **summary(totals[0]))
    if individual:
        result.update(single=summary(totals[1]), complement=summary(totals[2]))
    return result


def replay(engine, loss, data):
    """No optimizer/scheduler steps. Restore random state and discard all replay gradients."""
    optimizer = engine.optimizer
    if not isinstance(optimizer, torch.optim.AdamW) or getattr(engine, "scaler", None) is not None:
        raise ValueError("The two-teacher replay requires unscaled FSDP AdamW")
    rank, world = engine.get_data_parallel_rank(), engine.get_data_parallel_size()
    size = data.shape[0]
    choices = assignment("rollout_balanced", size * world, loss.update, loss.seed)
    route = torch.tensor(choices[rank * size : (rank + 1) * size], device=data["cmopd_route"].device)
    path = Path(loss.replay_dir) / f"step_{loss.update}"
    path.mkdir(parents=True, exist_ok=True)
    inputs = {
        k: [t.detach().cpu() for t in data[k].unbind()]
        for k in data.keys()
        if isinstance(data[k], torch.Tensor) and data[k].ndim
    }
    inputs["balanced"] = route.cpu()
    torch.save(inputs, path / f"rank_{rank}.pt")
    params = [(p, config) for config in optimizer.param_groups for p in config["params"] if p.requires_grad]

    def backward(routes):
        batch = data.clone(recurse=False)
        batch["cmopd_route"] = routes
        engine.optimizer_zero_grad()
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if route.is_cuda or torch.cuda.is_available() else []
        ):
            engine.forward_backward_batch(batch, loss_function=loss, forward_only=False)
        return [p.grad.detach().float().clone() if p.grad is not None else torch.zeros_like(p) for p, _ in params]

    try:
        reference = backward(torch.full_like(route, 2))
        prompt = "cmopd_prompt" in data

        def compare(routes):
            # Keep only one pair at a time. The reference and AdamW state are identical for both.
            return compare_shards(
                optimizer,
                params,
                [reference, backward(routes), backward(1 - routes)],
                engine.optimizer_config.clip_grad,
                engine.get_data_parallel_group(),
                individual=prompt,
            )

        metrics = compare(route)
        if prompt:
            metrics["prompt_balanced"] = compare(data["cmopd_route"])
        if rank == 0:
            source = "initial"
            if loss.update:
                checkpoint = Path(f"global_step_{loss.update}") / "actor"
                shard = path.parent.parent / checkpoint / f"optim_world_size_{world}_rank_0.pt"
                source = str(checkpoint) if shard.exists() else "in_memory"
            write_json(
                path / "comparison.json",
                dict(
                    pre_update_step=loss.update,
                    order=["simultaneous", "balanced", "complement"],
                    lr=[g["lr"] for g in optimizer.param_groups],
                    optimizer_source=source,
                    **metrics,
                ),
            )
    finally:
        engine.optimizer_zero_grad()
