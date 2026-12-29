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

import hashlib
import json
import sys
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from cmopd import bfcl, evaluate, probe, replay, restore, two
from cmopd.distill import matched_kl
from cmopd.experiments import MATCHED_RUNS, TWO_TEACHER_RUNS
from cmopd.run import overrides, verify_export


@pytest.mark.parametrize("run", MATCHED_RUNS)
def test_support_and_gradient(run):
    torch.manual_seed(42)
    s = torch.randn(6, 46, requires_grad=True)
    a, b = torch.randn(2, 6, 46)
    a[0] = b[0] = 0
    q = (a.softmax(-1) + b.softmax(-1)) / 2
    ids = q.argsort(dim=-1, descending=True, stable=True)[:, :16]
    q = q.gather(-1, ids)
    p = s.softmax(-1).gather(-1, ids)
    loss, mq, mp = matched_kl(s, [a, b], run)
    torch.testing.assert_close(q.sum(-1), mq)
    torch.testing.assert_close(p.sum(-1), mp)
    p = p / p.sum(-1, keepdim=True)
    q = q / mq[:, None]
    first, second = (p, q) if run.reverse else (q, p)
    target = (first * (first / second).log()).sum(-1)
    torch.testing.assert_close(loss, target)
    grad = torch.autograd.grad(loss.sum(), s)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(target.sum(), s)[0])
    assert grad[0, 16:].count_nonzero() == 0


def test_restore_and_pinning(tmp_path, monkeypatch):
    import huggingface_hub
    import transformers

    for role in restore.ROLES:
        monkeypatch.delenv(f"CMOPD_{role.upper()}_REPO", raising=False)
        monkeypatch.delenv(f"CMOPD_{role.upper()}_REVISION", raising=False)
    monkeypatch.delenv("CMOPD_HF_OWNER", raising=False)
    models = []
    files = {
        "config.json": b'{"model_type":"qwen2","vocab_size":3,"hidden_size":2,"num_hidden_layers":1}',
        "tokenizer.json": b"{}",
        "tokenizer_config.json": b"{}",
        "model.safetensors": b"weights",
    }

    def info(repo, revision, files_metadata):
        models.append((repo, revision))
        siblings = [
            SimpleNamespace(
                rfilename=name, size=len(content), lfs=SimpleNamespace(sha256=hashlib.sha256(content).hexdigest())
            )
            for name, content in files.items()
        ]
        return SimpleNamespace(sha="abc" if revision == "main" else revision, siblings=siblings)

    def download(repo_id, revision, token, allow_patterns, local_dir):
        assert revision == "abc"
        local_dir.mkdir(exist_ok=True)
        for name in allow_patterns:
            (local_dir / name).write_bytes(files[name])

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda token: SimpleNamespace(model_info=info))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: SimpleNamespace(get_vocab=lambda: {})
    )
    paths = restore.restore(tmp_path)
    assert models[1][0] == "oldpilluwu/c-mopd-teacher-accuracy-seed-42"
    assert models[2][0] == "oldpilluwu/c-mopd-teacher-format-seed-42"
    restore.restore(tmp_path)
    assert models[3:] == [(repo, "abc") for repo, _ in models[:3]]
    full = restore.restore(tmp_path / "full", students=True)
    assert len(full) == 8
    assert ("oldpilluwu/c-mopd-student-baseline-balanced-gdpo-seed-42", "main") in models
    (paths["accuracy"] / "model.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Corrupt"):
        restore.check_model(paths["accuracy"], json.loads((tmp_path / "sources.json").read_text())["accuracy"])
    monkeypatch.setenv("CMOPD_FORMAT_REVISION", "new")
    with pytest.raises(ValueError, match="Changed"):
        restore.restore(tmp_path)
    (paths["format"] / "model.safetensors.index.json").write_text('{"weight_map":{"x":"../base/model.safetensors"}}')
    with pytest.raises(RuntimeError):
        verify_export(paths["format"])


def test_rlla():
    answer = '<think>ok</think>\n<tool_call>\n{"name":"tool","parameters":{"x":"1"}}\n</tool_call>'
    good = evaluate.score_rlla(answer, answer)
    bad = evaluate.score_rlla("", answer)
    tool = evaluate.score_rlla(answer.split("\n", 1)[1], answer)
    assert good["joint"] and tool["tool"] and not tool["joint"]
    result = evaluate.prompt_metrics([bad, *[good] * 3, *[bad] * 5])
    assert result["joint/avg@8"] == 3 / 8 and result["joint/pass@8"] == 1 and result["joint/greedy"] == 0
    assert evaluate.prompt_metrics([good, *[bad] * 8])["joint/pass@8"] == 0
    text = "<think>ok</think>\n<response>okay</response>"
    abstain = evaluate.score_rlla(text, text)
    assert abstain["abstain"] and "joint" not in abstain
    assert not evaluate.score_rlla("", text)["abstain"]
    rows = [
        dict(id="1", category="call", benchmark="rlla", scores=[good] * 9),
        dict(id="2", category="no_call", benchmark="rlla", scores=[abstain] * 9),
    ]
    groups = evaluate.collect(rows)
    assert groups["rlla/call/joint/avg@8"] == {"1": 1}
    assert len(groups["rlla/all/score/sample_mean"]) == 2
    assert all(r["ci95"] == [0, 0] for r in evaluate.paired(groups, groups, 20).values())


def test_generate(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))

    def generate(prompts, sampling_params, use_tqdm):
        assert len(prompts) == 18 and sampling_params[9].temperature == 0
        assert [p.seed for p in sampling_params if p.temperature] == list(range(42, 58))
        return [SimpleNamespace(outputs=[SimpleNamespace(text=str(i), finish_reason="stop")]) for i in range(18)]

    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **kw: "prompt", encode=lambda *a, **kw: [3])
    llm = SimpleNamespace(generate=generate, get_tokenizer=lambda: tokenizer)
    tasks = [dict(id=i, messages=[], category="call") for i in range(2)]
    rows = list(evaluate.generate(llm, tasks, 1024))
    assert rows[1]["answers"] == list(map(str, range(9, 18)))
    assert bfcl.calls('<tool_call>\n{"name":"f","parameters":{}}\n</tool_call>') == [{"f": {}}]
    with pytest.raises(ValueError):
        bfcl.calls("<tool_call>bad</tool_call>")


def test_probe_qwen(tmp_path):
    from xml.etree import ElementTree

    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.set_num_threads(1)
    torch.manual_seed(10)
    config = Qwen2Config(
        vocab_size=40,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    s, a, b = [Qwen2ForCausalLM(config).eval().requires_grad_(False) for _ in range(3)]
    params = probe.blocks(s)
    results, matched, checks = probe.measure(s, [a, b], torch.arange(9), 4, params, True)
    assert max(checks.values()) < 1e-5
    assert len(params) == 7
    for name in (probe.OBJECTIVES[0], probe.OBJECTIVES[-1]):
        g = results[name]
        torch.testing.assert_close((g[0] + g[1]) / 2, g[2], rtol=1e-4, atol=1e-6)
    assert torch.equal(*[x[1:] for x in matched.values()])
    a, b = torch.randn(2, 8, 12)
    report = probe.curves(torch.stack([a, b, (a + b) / 2], dim=1), [1] * 8)
    probe.draw_curves(tmp_path, dict.fromkeys(probe.OBJECTIVES, report))
    assert len(ElementTree.parse(tmp_path / "balanced.svg").findall(".//{*}polyline")) == 8
    assert report["relative_bias"] < 1e-6
    assert set(report["balanced"]["format_rows_first_draw"]) == {4}
    for mode in ("balanced", "iid"):
        curve = report[mode]["curve"]
        assert len(curve) == 10 and curve[0]["predicted_rmse"] == pytest.approx(2 * curve[2]["predicted_rmse"])
        assert curve[0]["rmse"] == pytest.approx(curve[0]["predicted_rmse"], rel=0.3)


@pytest.mark.parametrize("prompt", [False, True])
def test_replay(tmp_path, monkeypatch, prompt):
    monkeypatch.setattr(replay.dist, "all_reduce", lambda *a, **kw: None)
    p = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    optim = torch.optim.AdamW([p], lr=0.01)
    for _ in range(2):
        init = p.detach().clone()
        grad = torch.tensor([0.2, -0.4])
        delta = replay.adamw_delta(init, grad, optim.state.get(p, {}), optim.param_groups[0])
        p.grad = grad
        optim.step()
        torch.testing.assert_close(p.detach() - init, delta)
    before = p.detach().clone()
    state = {k: v.clone() for k, v in optim.state[p].items()}
    loss = SimpleNamespace(update=50, seed=42, replay_dir=tmp_path)
    data = TensorDict(
        dict(
            cmopd_route=torch.tensor([2, 2]),
            input_ids=torch.nested.nested_tensor([torch.tensor([2, 3]), torch.tensor([4])], layout=torch.jagged),
        ),
        batch_size=[2],
    )

    if prompt:
        data["cmopd_prompt"] = torch.tensor([[0, 0], [0, 1]])
        data["cmopd_route"] = torch.tensor([0, 1])
    seen = []

    def backward(batch, loss_function, forward_only):
        torch.rand(1)
        seen.append(batch["cmopd_route"].tolist())
        route = batch["cmopd_route"][0]
        p.grad = torch.tensor([[4.0, 0.0], [0.0, 2.0], [2.0, 1.0]])[route]

    engine = SimpleNamespace(
        optimizer=optim,
        optimizer_config=SimpleNamespace(clip_grad=1.0),
        optimizer_zero_grad=optim.zero_grad,
        get_data_parallel_rank=lambda: 0,
        get_data_parallel_size=lambda: 1,
        get_data_parallel_group=lambda: None,
        forward_backward_batch=backward,
    )
    rng = torch.get_rng_state()
    replay.replay(engine, loss, data)
    result = json.loads((tmp_path / "step_50/comparison.json").read_text())
    assert result["raw"]["absolute_gap"] == 0 and result["clipped"]["absolute_gap"] > 0
    assert result["adamw_delta"]["absolute_gap"] > 0
    assert p.grad is None and torch.equal(before, p) and torch.equal(rng, torch.get_rng_state())
    assert data["cmopd_route"].tolist() == ([0, 1] if prompt else [2, 2])
    assert seen[0] == [2, 2]
    assert seen[3:] == ([[0, 1], [1, 0]] if prompt else [])
    if prompt:
        assert result["prompt_balanced"]["raw"]["absolute_gap"] == 0
        assert result["prompt_balanced"]["single"]["raw"]["absolute_gap"] > 0
        assert result["prompt_balanced"]["adamw_delta"] == result["adamw_delta"]
    for k, v in state.items():
        assert torch.equal(optim.state[p][k], v)


def test_job_list(tmp_path):
    args = two.configure(tmp_path, False, False)
    smoke = two.configure(tmp_path, True, False)
    assert args.teachers == smoke.teachers and smoke.root != args.root and args.steps == 150 and smoke.steps == 2
    assert len(TWO_TEACHER_RUNS) == 5
    for run in TWO_TEACHER_RUNS:
        assert run.schedule in (None, "smopd", "rollout_balanced")
        opts = overrides(run, args)
        assert "trainer.save_freq=50" in opts and "trainer.max_actor_ckpt_to_keep=3" in opts
        assert any("replay_dir" in o for o in opts) == (run.k is None)
        assert str(args.base) in " ".join(opts)


@pytest.mark.parametrize("count", [1, 32])
def test_probe_invariant_across_device_counts(count):
    expected = [(i // 8, 42 + i) for i in range(8 * count)]
    for world in (2, 4, 8):
        jobs = [list(probe.probe_jobs(rank, world, count)) for rank in range(world)]
        assert all(len(part) == count * 8 // world for part in jobs)
        assert sorted(job for part in jobs for job in part) == expected


@pytest.mark.parametrize("gpus", [4, 8])
def test_fresh_pod_and_restart(tmp_path, monkeypatch, gpus):
    """Exercise real subprocess orchestration with synthetic checkpoints and scored rows."""
    from pathlib import Path

    from cmopd.run import export_path

    args = two.configure(tmp_path, False, False)

    def weights(path):
        path.mkdir(parents=True, exist_ok=True)
        (path / "config.json").write_text("{}")
        (path / "model.safetensors").write_bytes(b"model")

    for model in (args.base, *args.teachers):
        weights(model)
    jobs = []

    def launch(cmd, env, check, **kw):
        assert check and "HF_TOKEN" not in env and "WANDB_API_KEY" not in env
        jobs.append(cmd[2])
        if cmd[2] == "verl.trainer.main_ppo":
            opts = {key: json.loads(value) for key, value in (o.split("=", 1) for o in cmd[3:])}
            assert opts["trainer.n_gpus_per_node"] == gpus
            assert opts["actor_rollout_ref.rollout.n"] == 8
            assert opts["data.train_batch_size"] == (8 if opts["trainer.total_training_steps"] == 2 else 32)
            name = opts["trainer.experiment_name"]
            out = Path(opts["trainer.default_local_dir"])
            for step in range(
                opts["trainer.save_freq"], opts["trainer.total_training_steps"] + 1, opts["trainer.save_freq"]
            ):
                path = export_path(out.parent, name, step)
                weights(path)
                for rank in range(gpus):
                    (path.parent / f"optim_world_size_{gpus}_rank_{rank}.pt").write_bytes(b"optim")
        elif cmd[2] == "torch.distributed.run":
            assert f"--nproc-per-node={gpus}" in cmd
            out = cmd[cmd.index("cmopd.probe") + 4]
            restore.write_json(out / "report.json", {})
        else:
            assert cmd[2] == "cmopd.evaluate" and len(env["CUDA_VISIBLE_DEVICES"]) == 1
            if gpus == 4:
                assert env["CUDA_VISIBLE_DEVICES"] in {"4", "5", "6", "7"}
            out = cmd[6]
            for benchmark in cmd[7:]:
                if benchmark == "--smoke":
                    continue
                folder = out / benchmark
                restore.write_json(
                    folder / "metrics.json", {"rlla/all/accuracy_reward/greedy": 1, "rlla/all/format/greedy": 1}
                )
                restore.write_json(
                    folder / "scores.json",
                    [dict(id="1", benchmark=benchmark, category="call", scores=[{"good": True}] * 9)],
                )

    monkeypatch.setenv("HF_TOKEN", "test-token")
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    if gpus == 4:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    else:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(two.subprocess, "run", launch)
    monkeypatch.setattr(two, "prepare", lambda path: None)
    monkeypatch.setattr(two, "restore", lambda path: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
    for _ in range(2):
        two.main(["all", "--output", str(tmp_path), "--no-wandb"])
    assert jobs.count("verl.trainer.main_ppo") == 10
    assert jobs.count("torch.distributed.run") == 5 + 13
    assert jobs.count("cmopd.evaluate") == 2 * (3 + 8)
    assert (args.root / "comparison.csv").is_file()
    assert len(json.loads((args.root / "paired.json").read_text())) == 6
