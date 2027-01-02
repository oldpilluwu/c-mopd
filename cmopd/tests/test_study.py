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

import itertools
import json
from types import SimpleNamespace

import pytest
import torch

from cmopd.diagnose import compare, probe
from cmopd.distill import LocalTeachers, divergence
from cmopd.experiments import EXPERIMENTS, FULL_STEP_RUNS, FUSION_RUNS, RUNS, assignment
from cmopd.rlla import compute_score
from cmopd.run import ROOT, overrides, parse_args
from cmopd.worker import ColocatedLoss


def test_sequential_launch_and_resume(tmp_path, monkeypatch):
    from cmopd import run

    args = ["--output", str(tmp_path), "--execute", "--smoke"]
    parsed = parse_args(args)
    launched = []

    def simulate_training(command, **kwargs):
        assert kwargs["check"]
        name = json.loads(next(a.split("=", 1)[1] for a in command if a.startswith("trainer.experiment_name=")))
        launched.append(name)
        export = run.export_path(parsed.root, name, 2)
        export.mkdir(parents=True)
        (export / "config.json").write_text("{}")
        (export / "model.safetensors.index.json").write_text('{"weight_map":{"lm_head":"shard.safetensors"}}')
        (export / "shard.safetensors").write_bytes(b"x")

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(run, "prepare", lambda _: None)
    monkeypatch.setattr(run.subprocess, "run", simulate_training)
    with pytest.raises(FileNotFoundError):
        run.main(args + ["--only", "smopd_forward_kl_top16"])
    run.main(args)
    run.main(args)
    assert launched == [r.name for r in RUNS]


@pytest.fixture(scope="module", autouse=True)
def cpu():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_hydra_study():
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    assert len(RUNS) == 13 and len(FUSION_RUNS) == 4 and len(EXPERIMENTS) == 25
    assert [r.name for r in RUNS if r.k is None] == [
        "smopd_forward_kl_full_vocab",
        "rollout_balanced_forward_kl_full_vocab",
    ]
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        for run in EXPERIMENTS.values():
            cfg = compose(config_name="ppo_trainer", overrides=overrides(run, parse_args([])))
            OmegaConf.resolve(cfg)
            assert cfg.trainer.n_gpus_per_node == 8 and not cfg.distillation.enabled
            assert list(cfg.algorithm.gdpo_reward_weights) == list(run.weights)
            assert cfg.trainer.total_training_steps == 150
            actor = cfg.actor_rollout_ref.actor
            assert actor.ppo_mini_batch_size == cfg.data.train_batch_size
            assert not cfg.actor_rollout_ref.model.use_fused_kernels
            if run.schedule:
                assert actor.cmopd.experiment == run.name
                assert "teacher_accuracy_gdpo" in actor.cmopd.accuracy_path
            else:
                assert not actor.get("cmopd")


def test_global_routing():
    from tensordict import TensorDict

    for run in [*RUNS[3:], *FULL_STEP_RUNS]:
        for update in (0, 1, 11):
            parts = []
            for rank in range(8):
                td = TensorDict({}, batch_size=[3])
                worker = SimpleNamespace(experiment=run, seed=7)
                ColocatedLoss.assign_teachers(worker, td, update, rank, 8)
                parts.extend(td["cmopd_route"].tolist())
            assert parts == assignment(run.schedule, 24, update, 7)
            if run.schedule == "rollout_balanced":
                assert parts.count(0) == parts.count(1) == 12
            elif run.schedule == "smopd":
                assert parts == [2] * 24
            elif run.schedule == "alternating_step":
                assert parts == [update % 2] * 24
            else:
                assert len(set(parts)) == 1
    with pytest.raises(ValueError):
        assignment("rollout_balanced", 7, 1, 2)


def test_reward_independence():
    gt = '<think>x</think>\n<tool_call>\n{"name":"abc","parameters":{}}\n</tool_call>'
    for text, expected in [(gt, (3, 1)), (gt.split("\n", 1)[1], (3, 0)), ("bad", (-3, 0))]:
        res = compute_score("rlla", text, gt, {})
        assert (res["accuracy_reward"], res["format_reward"]) == expected
        assert res["score"] == sum(expected)


def test_exact_expected_gradient():
    torch.manual_seed(7)
    s = torch.randn(4, 31, requires_grad=True)
    teachers = list(torch.randn(2, 4, 31).unbind())
    ref = divergence(s, teachers, EXPERIMENTS["smopd_forward_kl_full_vocab"]).mean()
    expected = torch.autograd.grad(ref, s)[0]
    grads = []
    for indices in itertools.combinations(range(4), 2):
        t = torch.stack([teachers[int(i in indices)][i] for i in range(4)])
        loss = divergence(s, [t], EXPERIMENTS["rollout_balanced_forward_kl_full_vocab"]).mean()
        grads.append(torch.autograd.grad(loss, s)[0])
    torch.testing.assert_close(torch.stack(grads).mean(0), expected, atol=1e-7, rtol=1e-5)


def test_reverse_student_support():
    torch.manual_seed(5)
    s = torch.randn(3, 29, requires_grad=True)
    teachers = list(torch.randn(2, 3, 29).unbind())
    ids = s.topk(16).indices
    p = s.gather(-1, ids).softmax(-1)
    q = torch.stack([t.softmax(-1) for t in teachers]).mean(0).gather(-1, ids)
    q = q / q.sum(-1, keepdim=True)
    actual = divergence(s, teachers, EXPERIMENTS["smopd_reverse_kl_top16"])
    torch.testing.assert_close(actual, (p * (p.log() - q.log())).sum(-1))
    grad = torch.autograd.grad(actual.sum(), s)[0]
    assert grad.scatter(-1, ids, 0).count_nonzero() == 0


def test_pooled_topk_duplicate_ids():
    s = torch.randn(2, 23, requires_grad=True)
    t = torch.arange(23.0).repeat(2, 1)
    # Two identical teachers contribute two copies each of their top eight candidates.
    actual = divergence(s, [t, t], EXPERIMENTS["smopd_forward_kl_top16"])
    log_q = t[:, -8:].log_softmax(-1)
    expected = (log_q.exp() * (log_q - s.log_softmax(-1)[:, -8:])).sum(-1)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("run", FUSION_RUNS, ids=lambda r: r.name)
def test_fusion_forward_and_backward(run):
    torch.manual_seed(31)
    student = torch.randn(3, 50, requires_grad=True)
    # Disjoint peaks, overlapping supports, and a consensus token (32) outside
    # both teachers' top 16 on row zero. It wins after full-vocabulary fusion.
    a, b = torch.randn(2, 3, 50).unbind()
    a[0, :16] += 10
    b[0, 16:32] += 10
    a[0, 32] = b[0, 32] = 7
    b[2] = a[2]
    a, b = a.detach().requires_grad_(), b.detach().requires_grad_()
    loss = divergence(student, [a, b], run)
    with torch.no_grad():
        q = ((a + b) / 2).softmax(-1) if run.logit_fusion else (a.softmax(-1) + b.softmax(-1)) / 2
        if run.reverse:
            ids = student.topk(16).indices
        elif run.combined_topk:
            ids = q.topk(16).indices
        else:
            supports = []
            for x, y, mass in zip(a, b, q, strict=True):
                union = set(x.topk(16).indices.tolist()) | set(y.topk(16).indices.tolist())
                supports.append(sorted(union, key=lambda i: mass[i], reverse=True)[:16])
            ids = torch.tensor(supports)
        if run.logit_fusion and not run.reverse:
            assert (32 in ids[0]) == run.combined_topk
        q = q.gather(-1, ids)
        q = q / q.sum(-1, keepdim=True)
    if run.reverse:
        p = student.gather(-1, ids).softmax(-1)
        expected = (p * (p.log() - q.log())).sum(-1)
    else:
        expected = (q * (q.log() - student.log_softmax(-1).gather(-1, ids))).sum(-1)
    torch.testing.assert_close(loss, expected)
    loss.sum().backward()
    torch.testing.assert_close(student.grad, torch.autograd.grad(expected.sum(), student)[0])
    assert a.grad is None and b.grad is None
    # A constant shift per teacher must not affect a fused distribution.
    torch.testing.assert_close(loss, divergence(student, [b + 20, a - 12], run), atol=2e-6, rtol=1e-5)


def test_combined_probability_can_select_token_outside_both_topk():
    a = torch.full((1, 33), -20.0)
    b = a.clone()
    a[0, :16] = b[0, 16:32] = 0
    a[0, 32] = b[0, 32] = -0.1
    student = torch.zeros_like(a, requires_grad=True)
    loss = divergence(student, [a, b], EXPERIMENTS["smopd_forward_kl_top16_combined"])
    # Forward KL gradient equals p - q. Token 32 has the highest mixture mass.
    target = student.softmax(-1) - torch.autograd.grad(loss.sum(), student)[0]
    assert target.argmax().item() == 32
    assert (target > 1e-6).sum().item() == 16


def test_reverse_logit_fusion_gradient_equals_mean_of_single_teachers():
    torch.manual_seed(11)
    student = torch.randn(5, 47, requires_grad=True)
    teachers = list(torch.randn(2, 5, 47).unbind())

    def gradient(targets, name):
        loss = divergence(student, targets, EXPERIMENTS[name]).sum()
        return torch.autograd.grad(loss, student)[0]

    fused = gradient(teachers, "smopd_logit_fusion_reverse_kl_top16")
    individual = [gradient([t], "smopd_reverse_kl_top16") for t in teachers]
    torch.testing.assert_close(fused, torch.stack(individual).mean(0), atol=1e-6, rtol=1e-5)
    assert fused.scatter(-1, student.topk(16).indices, 0).count_nonzero() == 0


def test_fixed_student_diagnostic():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    run = EXPERIMENTS["smopd_forward_kl_full_vocab"]
    teachers = LocalTeachers([Qwen2ForCausalLM(cfg) for _ in range(2)], run, 2)
    student = Qwen2ForCausalLM(cfg).eval().requires_grad_(False)
    weight = student.model.norm.weight.requires_grad_(True)
    before = weight.detach().clone()
    results = torch.stack([probe(student, teachers, torch.randint(0, 32, (7,)), 3, weight) for _ in range(8)])
    report = compare(results, seed=12, draws=(1, 2, 32))
    assert len(report) == 9
    assert report[0]["equal_weight_relative_gap"] < 1e-5
    assert report[-1]["relative_error"] < 1e-5
    assert report[-1]["cosine"] > 0.99999
    torch.testing.assert_close(before, weight)


@pytest.mark.parametrize("run", [r for r in EXPERIMENTS.values() if r.schedule], ids=lambda r: r.name)
def test_qwen_packed_loss_and_gradient(run):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(4)
    cfg = Qwen2Config(
        vocab_size=35,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    models = [Qwen2ForCausalLM(cfg) for _ in range(2)]
    teachers = LocalTeachers(models, run, chunk_size=2)
    tokens = [torch.tensor([1, 2, 3, 4, 5]), torch.tensor([6, 7, 8, 9, 10, 11])]
    masks = [torch.tensor([1, 0, 1]), torch.tensor([1, 1])]
    routes = [0, 1] if run.schedule == "prompt_balanced" else assignment(run.schedule, 2, 1, 3)
    logits = torch.randn(11, 35, requires_grad=True)

    def nested(rows):
        return torch.nested.nested_tensor(rows, layout=torch.jagged)

    actual = teachers.loss_sum(logits, nested(tokens), nested(masks), torch.tensor(routes))
    expected = 0
    for route, ids, prompt, pred in zip(routes, tokens, (2, 4), logits.split([5, 6]), strict=True):
        selected = [0, 1] if route == 2 else [route]
        for j in [1, 3] if prompt == 2 else [3, 4]:
            targets = [models[i](ids[None, : j + 1]).logits[:, -1] for i in selected]
            expected = expected + divergence(pred[j : j + 1], targets, run).sum()
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0])
    assert all(not p.requires_grad and p.grad is None for m in models for p in m.parameters())
