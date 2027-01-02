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


"""Fixed-prefix KL probes. Both teachers are available offline for measuring the routing error."""

import math

import torch

KS = (8, 16, 32, 64)


def objectives(sweep=True):
    if not sweep:
        return ["forward_full", "reverse_full", "forward_student_16", "reverse_student_16"]
    return [
        "forward_full",
        "reverse_full",
        *(f"{mode}_{k}" for k in KS for mode in ("forward_student", "reverse_student", "forward_teacher")),
    ]


def parameters(student):
    """Thirteen Qwen2 norm vectors at 3B, partitioned into four disjoint groups."""
    layers = student.model.layers
    groups = {"final": [student.model.norm.weight]}
    for label, center in zip(("early", "middle", "late"), (0, len(layers) // 2, len(layers) - 2), strict=True):
        groups[label] = [
            weight
            for layer in layers[center : center + 2]
            for weight in (layer.input_layernorm.weight, layer.post_attention_layernorm.weight)
        ]
    params = [p.requires_grad_(True) for group in groups.values() for p in group]
    if len(set(map(id, params))) != len(params):
        raise ValueError("Need distinct layer pairs")
    return params, {k: sum(p.numel() for p in group) for k, group in groups.items()}


def losses(student, a, b, *, sweep=True):
    """Yield sums for A, B, and an independently formed simultaneous target, plus support mass sums."""
    # Predictions align with the prefix immediately before each valid response token.
    if a.shape != student.shape or b.shape != a.shape or max(KS) > student.size(-1):
        raise ValueError("Incompatible logits or support")
    a, b = a.detach(), b.detach()
    lp = student.log_softmax(-1)
    la, lb = a.log_softmax(-1), b.log_softmax(-1)

    def forward(x, y):
        return (x.exp() * (x - y)).sum()

    def common(label, p, x, y, mass):
        mean = torch.logaddexp(x, y) - math.log(2)
        yield "forward_" + label, (forward(x, p), forward(y, p), forward(mean, p)), mass
        geo = ((x + y) * 0.5).log_softmax(-1)
        yield "reverse_" + label, (forward(p, x), forward(p, y), forward(p, geo)), mass

    yield from common("full", lp, la, lb, student.new_full((2,), student.size(0)))
    # Select the support exactly once per distribution and reuse nested prefixes.
    # Use identical top-64 selection even for A alone, including ties at rank 16.
    ids = student.detach().topk(max(KS), dim=-1).indices
    if sweep:
        ia, ib = [z.topk(max(KS), dim=-1).indices for z in (a, b)]
    for k in KS if sweep else (16,):
        s = ids[:, :k]
        x, y = [z.gather(-1, s) for z in (la, lb)]
        mass = torch.stack([lp.detach().gather(-1, s).exp().sum(), (x.exp().sum() + y.exp().sum()) * 0.5])
        yield from common(
            f"student_{k}", student.gather(-1, s).log_softmax(-1), x.log_softmax(-1), y.log_softmax(-1), mass
        )
        if not sweep:
            continue
        # Independent teacher supports. Keep the full student denominator. Coalesce
        # duplicate IDs across teachers before evaluating the simultaneous KL.
        i, j = ia[:, :k], ib[:, :k]
        x, y = la.gather(-1, i), lb.gather(-1, j)
        q, r = x.log_softmax(-1), y.log_softmax(-1)
        union, order = torch.cat((i, j), -1).sort(-1)
        start = torch.ones_like(union)
        start[:, 1:] = (union[:, 1:] != union[:, :-1]).long()
        group = start.cumsum(-1) - 1
        weights = torch.cat((q.exp(), r.exp()), -1).gather(-1, order) * 0.5
        merged = torch.zeros_like(weights).scatter_add_(-1, group, weights).gather(-1, group)
        pred = lp.gather(-1, union)
        both = (weights * (merged.clamp_min(torch.finfo(merged.dtype).tiny).log() - pred)).sum()
        mass = torch.stack([(pred.detach().exp() * start).sum(), (x.exp().sum() + y.exp().sum()) * 0.5])
        yield f"forward_teacher_{k}", (forward(q, lp.gather(-1, i)), forward(r, lp.gather(-1, j)), both), mass


def measure(student, teachers, params, ids, length, *, sweep=True):
    """One forward per model per response. Release each objective graph before moving on."""

    def logits(model):
        return model(ids[None], use_cache=False, logits_to_keep=length + 1).logits[0, -length - 1 : -1].float()

    with torch.no_grad():
        a, b = map(logits, teachers)
    pred = logits(student)
    rows, masses = [], []
    for _, terms, mass in losses(pred, a, b, sweep=sweep):
        rows.append(
            torch.stack(
                [
                    torch.cat([g.flatten() for g in torch.autograd.grad(term, params, retain_graph=True)])
                    for term in terms
                ]
            )
        )
        masses.append(mass)
    return torch.stack(rows).detach().cpu(), torch.stack(masses).cpu()


@torch.no_grad()
def generate(student, tokenizer, messages, device, seed, limit):
    """Sample one group with eight independent sequences. Strip batch padding after first EOS."""
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    ).to(device)
    start = prompt.input_ids.size(1)
    torch.manual_seed(seed)
    eos = student.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    stop = torch.as_tensor(eos).reshape(-1)
    sequences = student.generate(
        **prompt,
        num_return_sequences=8,
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        use_cache=True,
        max_new_tokens=limit,
        eos_token_id=stop.tolist(),
        pad_token_id=int(stop[0]) if tokenizer.pad_token_id is None else tokenizer.pad_token_id,
    ).cpu()
    for row in sequences:
        ends = torch.isin(row[start:], stop).nonzero()
        length = int(ends[0, 0]) + 1 if len(ends) else len(row) - start
        if length < 1:
            raise ValueError("Empty rollout")
        yield row[: start + length].to(device), length
