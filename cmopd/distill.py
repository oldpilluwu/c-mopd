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

"""Local frozen Qwen teachers. Only the student's response predictions carry gradients."""

import math
from contextlib import nullcontext

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.checkpoint import checkpoint

from .experiments import ACCURACY, BOTH, FORMAT, Experiment


def _mean_logits(teachers, ids=None):
    # Gather before converting to FP32 when the support is already known.
    values = [(t if ids is None else t.gather(-1, ids)).float() for t in teachers]
    return values[0] if len(values) == 1 else (values[0] + values[1]) * 0.5


def _pooled_logits(teachers, k):
    # Rank each distinct candidate once, using both teachers' scores even if
    # only one of them proposed the token. There are at least k unique IDs.
    candidates = torch.cat([t.topk(k).indices for t in teachers], dim=-1).sort(-1).values
    scores = _mean_logits(teachers, candidates)
    scores[:, 1:].masked_fill_(candidates[:, 1:] == candidates[:, :-1], -torch.inf)
    scores, keep = scores.topk(k)
    return scores, candidates.gather(-1, keep)


def matched_kl(student, teachers, experiment):
    """Choose support once from the arithmetic mixture. Return KL and retained masses."""
    if len(teachers) != 2:
        raise ValueError("The matched comparison needs both teachers")
    with torch.no_grad():
        a, b = (t.float().log_softmax(-1) for t in teachers)
        mixture = torch.logaddexp(a, b) - math.log(2)
        # Stable ordering breaks ties by vocabulary ID, including ties at the cutoff.
        ids = mixture.argsort(dim=-1, descending=True, stable=True)[:, : experiment.k].contiguous()
        selected = mixture.gather(-1, ids)
        log_q = selected.log_softmax(-1)
        teacher_mass = selected.logsumexp(-1).exp()
        student_mass = student.float().log_softmax(-1).gather(-1, ids).logsumexp(-1).exp()
    log_p = student.gather(-1, ids).float().log_softmax(-1)
    source, target = (log_p, log_q) if experiment.reverse else (log_q, log_p)
    return (source.exp() * (source - target)).sum(-1), teacher_mass, student_mass


def student_forward_kl(student, teachers, k):
    """Freeze the student's IDs, normalize each teacher there, then mix probabilities."""
    if not k or not 1 <= k <= min(64, student.shape[-1]):
        raise ValueError("Invalid student support")
    with torch.no_grad():
        # Match Phase 1's nested top-64 support, including its tie breaking.
        ids = student.detach().topk(min(64, student.shape[-1])).indices[:, :k]
        logs = [t.gather(-1, ids).float().log_softmax(-1) for t in teachers]
        target = logs[0] if len(logs) == 1 else torch.logaddexp(*logs) - math.log(2)
    pred = student.gather(-1, ids).float().log_softmax(-1)
    return (target.exp() * (target - pred)).sum(-1)


def divergence(student: torch.Tensor, teachers: list[torch.Tensor], experiment: Experiment) -> torch.Tensor:
    """Per-position KL. Inputs are raw [tokens, vocab] logits, evaluated at temperature one."""
    if len(teachers) not in (1, 2) or any(t.shape != student.shape for t in teachers):
        raise ValueError("Each teacher must match the student's token and vocabulary dimensions")
    if experiment.student_topk:
        return student_forward_kl(student, teachers, experiment.k)
    if experiment.renormalize_both:
        return matched_kl(student, teachers, experiment)[0]
    k = experiment.k
    student = student.float()
    with torch.no_grad():
        if experiment.logit_fusion:
            if k is None:
                raise ValueError("Logit fusion requires top-k support")
            if experiment.reverse:
                ids = student.topk(k).indices
                scores = _mean_logits(teachers, ids)
            elif experiment.combined_topk or len(teachers) == 1:
                scores, ids = _mean_logits(teachers).topk(k)
            else:
                scores, ids = _pooled_logits(teachers, k)
            log_q = scores.log_softmax(-1)
            prob = log_q.exp()
        elif k is not None and not experiment.reverse and not experiment.combined_topk:
            # SMOPD Eq. 6: pool equally weighted candidates, prune to k BEFORE coalescing
            # repeated IDs. The common log(1/M) cancels under support normalization.
            entries = [t.float().log_softmax(-1).topk(k) for t in teachers]
            ids = torch.cat([e.indices for e in entries], -1)
            scores = torch.cat([e.values for e in entries], -1)
            if len(entries) > 1:
                scores, keep = scores.topk(k)
                ids = ids.gather(-1, keep)
            ids, order = ids.sort(-1)
            prob = scores.gather(-1, order).softmax(-1)
            groups = torch.cat([torch.zeros_like(ids[:, :1]), ids[:, 1:] != ids[:, :-1]], -1).cumsum(-1)
            mass = torch.zeros_like(prob).scatter_add_(-1, groups, prob).gather(-1, groups)
            log_q = mass.clamp_min(torch.finfo(mass.dtype).tiny).log()
        else:
            logs = [t.float().log_softmax(-1) for t in teachers]
            log_q = logs[0] if len(logs) == 1 else torch.logaddexp(*logs) - math.log(2)
            if experiment.reverse:
                if k is None:
                    raise ValueError("Reverse KL requires a student top-k support")
                ids = student.topk(k).indices
                log_q = log_q.gather(-1, ids).log_softmax(-1)
            elif k is not None:
                scores, ids = log_q.topk(k)
                log_q = scores.log_softmax(-1)
                prob = log_q.exp()

    if experiment.reverse:
        log_p = student.gather(-1, ids).log_softmax(-1)
        return (log_p.exp() * (log_p - log_q)).sum(-1)
    log_p = student.log_softmax(-1)
    if k is None:
        return (log_q.exp() * (log_q - log_p)).sum(-1)
    # As in a sparse target over the whole vocabulary, student mass outside k is penalized.
    return (prob * (log_q - log_p.gather(-1, ids))).sum(-1)


class LocalTeachers:
    def __init__(self, models, experiment, chunk_size):
        if len(models) != 2 or chunk_size < 1 or not experiment.schedule:
            raise ValueError("Expected two specialists, a distillation experiment and positive chunk size")
        self.models = [model.eval().requires_grad_(False) for model in models]
        self.experiment = experiment
        self.chunk_size = chunk_size
        self.profile = None

    @classmethod
    def load(cls, paths, experiment, chunk_size, device):
        from transformers import AutoModelForCausalLM

        models = []
        for path in paths:
            model = AutoModelForCausalLM.from_pretrained(
                path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            if model.config.model_type != "qwen2":
                raise ValueError(f"Expected a Qwen2.5 specialist in {path}")
            models.append(model.to(device))
        return cls(models, experiment, chunk_size)

    @torch.no_grad()
    def _encode(self, teacher, sequences, positions):
        # Right padding isolates examples even when the student uses packed FlashAttention.
        lengths = torch.tensor([len(seq) for seq in sequences], device=sequences[0].device)
        tokens = pad_sequence(sequences, batch_first=True, padding_value=0)
        mask = torch.arange(tokens.shape[1], device=tokens.device) < lengths[:, None]
        hidden = teacher.model(input_ids=tokens, attention_mask=mask.long(), use_cache=False).last_hidden_state
        return torch.cat([row[pos] for row, pos in zip(hidden, positions, strict=True)])

    def _chunk(self, logits, teacher_ids, *states):
        timer = self.profile.head(states) if self.profile is not None else nullcontext()
        with torch.no_grad(), timer:
            targets = [self.models[i].lm_head(h) for i, h in zip(teacher_ids, states, strict=True)]
        if self.profile is not None:
            self.profile.logits(targets)
        if self.experiment.renormalize_both:
            return tuple(v.sum() for v in matched_kl(logits, targets, self.experiment))
        return divergence(logits, targets, self.experiment).sum()

    def loss_sum(self, logits, input_ids, response_mask, routes, stats=None):
        """Align packed student logits with the prefix *before* each valid response token."""
        if logits.ndim != 2 or input_ids.values().numel() != logits.shape[0]:
            raise ValueError("Expected unpadded, non-sequence-parallel packed LM logits")
        if not (len(routes) == input_ids.size(0) == response_mask.size(0)):
            raise ValueError("One teacher assignment is required per rollout")
        by_route = {ACCURACY: [], FORMAT: [], BOTH: []}
        offset = 0
        for seq, mask, route in zip(input_ids.unbind(), response_mask.unbind(), routes.tolist(), strict=True):
            if len(seq) <= len(mask):
                raise ValueError("Each response requires at least one prompt token")
            pos = mask.nonzero(as_tuple=True)[0] + len(seq) - len(mask) - 1
            if pos.numel():
                by_route[route].append((seq, pos, pos + offset))
            offset += len(seq)

        total = logits[:0].sum().float()
        for route, rows in by_route.items():
            if not rows:
                continue
            selected = (ACCURACY, FORMAT) if route == BOTH else (route,)
            sequences, positions, packed = zip(*rows, strict=True)
            timer = self.profile.encoder(sequences, positions, selected) if self.profile is not None else nullcontext()
            with timer:
                states = [self._encode(self.models[i], sequences, positions) for i in selected]
            indices = torch.cat(packed)
            # Retain hidden states, not teacher vocabulary tensors, for backward.
            # One index_select per group avoids a full packed-logit gradient per chunk.
            predictions = logits.index_select(0, indices)
            for index, part in enumerate(predictions.split(self.chunk_size)):
                start = index * self.chunk_size
                span = slice(start, start + self.chunk_size)
                result = checkpoint(
                    self._chunk,
                    part,
                    selected,
                    *(h[span] for h in states),
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
                if self.experiment.renormalize_both:
                    result, teacher_mass, student_mass = result
                    if stats is not None:
                        for name, value in (("teacher_mass", teacher_mass), ("student_mass", student_mass)):
                            stats[name] = stats.get(name, 0) + value
                total = total + result
        return total
