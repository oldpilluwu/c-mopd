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

import json
from itertools import combinations, permutations
from types import SimpleNamespace

import pytest
import torch

from cmopd import diagnose
from cmopd.variance import routing_variance


@pytest.mark.parametrize(("batch", "teachers"), [(8, 2), (4, 4), (8, 8)])
def test_exact_moments(batch, teachers):
    g = torch.randn(batch, teachers + 1, 3, generator=torch.Generator().manual_seed(42), dtype=torch.double)
    report = routing_variance(g, 37)
    ref = g[:, -1].sum(0) / 37
    choices = torch.tensor(sorted(set(permutations(list(range(teachers)) * (batch // teachers)))))
    step = g[:, :-1].sum(0) / 37
    balanced = g[torch.arange(batch), choices].sum(1) / 37
    for key, draws in (("random_step", step), ("rollout_balanced", balanced)):
        var = draws.var(0, correction=0).sum()
        assert report[key]["variance_trace"] == pytest.approx(var.item())
        assert report[key]["relative_variance"] == pytest.approx((var / ref.square().sum()).item())
        mse = (draws - ref).square().sum(1).mean() / ref.square().sum()
        assert report[key]["relative_mse"] == pytest.approx(mse.item())
    alt = report["alternating_step"]
    for k in range(1, teachers + 1):
        subsets = torch.tensor(list(combinations(range(teachers), k)))
        var = step[subsets].mean(1).var(0, correction=0).sum()
        assert report["subset_step_by_size"][str(k)]["variance_trace"] == pytest.approx(var.item())
    assert alt["phase_dispersion_trace"] == report["random_step"]["variance_trace"]
    assert alt["fixed_phase_variance_trace"] == alt["cycle_average"]["variance_trace"] == 0
    assert alt["cycle_average"]["relative_mse"] == report["random_step"]["relative_squared_bias"]
    assert alt["phase_relative_squared_errors"] == pytest.approx(
        ((step - ref).square().sum(1) / ref.square().sum()).tolist()
    )


def test_step_and_balanced_change_order_with_teacher_disagreement():
    g = torch.tensor([[[2.0], [0.0], [1.0]]] * 2)
    result = routing_variance(g, 2)
    assert result["random_step"]["relative_variance"] == 1
    assert result["rollout_balanced"]["relative_variance"] == 0
    g[1, :2] = g[1, :2].flip(0)
    result = routing_variance(g, 2)
    assert result["random_step"]["relative_variance"] == 0
    assert result["rollout_balanced"]["relative_variance"] == 1
    for bad, count in [(g[:1], 1), (g, 0), (g * 0, 2), (g * float("nan"), 2)]:
        with pytest.raises(ValueError):
            routing_variance(bad, count)


def test_probe_reduces_over_global_tokens(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnose.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(diagnose.dist, "all_reduce", lambda length: length.mul_(8))
    monkeypatch.setattr(diagnose.dist, "all_gather", lambda out, x: [t.copy_(x) for t in out])
    monkeypatch.setattr(diagnose, "sample", lambda s, t, p, *args: (None, p))
    monkeypatch.setattr(diagnose, "probe", lambda *args: torch.tensor([[2.0], [0.0], [1.0]]))
    prompts = [SimpleNamespace(as_py=lambda: 1), SimpleNamespace(as_py=lambda: 3)]
    args = SimpleNamespace(seed=43, teacher_seed=42, prompt_index=0, prompt_count=2, smoke=False, wandb=False)
    teachers = SimpleNamespace(experiment=SimpleNamespace(name="smopd_forward_kl_full_vocab"))
    diagnose.variance_report(None, None, teachers, prompts, None, "cpu", args, tmp_path)
    report = json.loads((tmp_path / "variance_prompt_0_count_2_teachers_42.json").read_text())
    assert [r["response_tokens"] for r in report["prompts"]] == [8, 24]
    assert report["batch"]["rollouts"] == 16
    assert report["batch"]["reference_norm"] == 0.5
    assert report["batch"]["random_step"]["variance_trace"] == 0.25
