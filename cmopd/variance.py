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

"""Exact conditional routing moments for frozen rollouts and uniform teacher weights."""

import torch


def prompt_variance(disagreement: torch.Tensor, responses: int) -> dict:
    """Exact two-teacher moments for token-normalized half-differences in prompt-major order."""
    n = len(disagreement)
    if responses < 2 or responses % 2 or not n or n % responses:
        raise ValueError("Expected complete equal-sized prompt groups with an even number of responses")
    groups = disagreement.double().reshape(n // responses, responses, -1)
    means = groups.mean(1, keepdim=True)
    within = (groups - means).square().sum().item()
    between = responses * (means - means.mean(0)).square().sum().item()
    total = within + between
    global_var = n / (n - 1) * total
    prompt_var = responses / (responses - 1) * within
    return dict(
        variance=prompt_var,
        between_share=between / total if total else None,
        threshold=(len(groups) - 1) / (n - 1),
        reduction=1 - prompt_var / global_var if global_var else None,
    )


def routing_variance(gradients: torch.Tensor, token_count: int) -> dict:
    """Input [B, M+1, ...] contains token-sum gradients for M teachers and the simultaneous target.

    The scalar variance is trace(Cov(G)) = E ||G - E G||². No sampling or
    independence assumption between rows of the balanced assignment is needed.
    """
    if gradients.ndim < 3 or token_count < 1:
        raise ValueError("Expected [rollouts, teachers + 1, parameters] and a positive token count")
    batch, columns = gradients.shape[:2]
    teachers = columns - 1
    if teachers < 2 or batch == 0 or batch % teachers:
        raise ValueError("Exact balance needs at least two teachers and a divisible rollout count")
    g = gradients.detach().double().flatten(2) / token_count
    if not torch.isfinite(g).all():
        raise ValueError("Non-finite probe gradients")
    reference = g[:, -1].sum(0)
    norm_sq = reference.square().sum()
    if norm_sq == 0:
        raise ValueError("Zero simultaneous gradient: relative error is undefined")
    single = g[:, :-1]
    mean = single.mean(1).sum(0)
    bias_sq = (mean - reference).square().sum()
    centered = single - single.mean(1, keepdim=True)
    # A random step draws a single column for all rows. For a balanced
    # random permutation, distinct rows have covariance factor -1/(B-1).
    step = centered.sum(0).square().sum(-1).mean()
    residual = centered - centered.mean(0, keepdim=True)
    balanced = residual.square().sum() * batch / (teachers * (batch - 1))

    def moments(variance, squared_bias):
        return {
            "variance_trace": float(variance),
            "relative_variance": float(variance / norm_sq),
            "relative_squared_bias": float(squared_bias / norm_sq),
            "relative_mse": float((variance + squared_bias) / norm_sq),
        }

    phases = single.sum(0)
    return {
        "rollouts": batch,
        "teacher_count": teachers,
        "response_tokens": token_count,
        "reference_norm": float(norm_sq.sqrt()),
        "smopd": moments(0.0, 0.0),
        "rollout_balanced": moments(balanced, bias_sq),
        "random_step": moments(step, bias_sq),
        # A uniform subset of k distinct teachers scores every rollout in the step.
        # The finite-population correction holds for full probability mixtures.
        "subset_step_by_size": {
            str(k): moments(step * (teachers - k) / (k * (teachers - 1)), bias_sq) for k in range(1, teachers + 1)
        },
        # At a fixed phase the alternating estimator is deterministic. Its
        # dispersion over phases equals random-step variance, not zero.
        "alternating_step": {
            "fixed_phase_variance_trace": 0.0,
            "phase_relative_squared_errors": ((phases - reference).square().sum(-1) / norm_sq).tolist(),
            "phase_dispersion_trace": float(step),
            "cycle_average": moments(0.0, bias_sq),
        },
    }
