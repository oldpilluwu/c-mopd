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

"""Forward KL alignment, checkpointed teacher costs and fresh-pod sequencing."""

import csv
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cmopd import extend, pb, phase1, phase1_loss, phase2, scale, teacher_profile
from cmopd.distill import LocalTeachers, divergence
from cmopd.experiments import TOP32_RUNS, prompt_assignment
from cmopd.restore import write_json
from cmopd.run import export_path


def test_student_top32_matches_phase1_and_complement():
    torch.manual_seed(25)
    sim, pb_run = TOP32_RUNS
    s = torch.randn(16, 91, requires_grad=True)
    a, b = [torch.randn_like(s) for _ in range(2)]
    # Large excluded logits make truncation before versus after mixing distinguishable.
    a.scatter_(1, s.detach().argmin(-1, keepdim=True), 20)
    ids = s.detach().topk(64).indices[:, :32]
    q = (a.gather(-1, ids).softmax(-1) + b.gather(-1, ids).softmax(-1)) / 2
    expected = (q * (q.log() - s.gather(-1, ids).log_softmax(-1))).sum(-1)
    actual = divergence(s, [a, b], sim)
    torch.testing.assert_close(actual, expected)
    terms = next(t for name, t, _ in phase1_loss.losses(s, a, b, direction="forward") if name == "forward_student_32")
    routes = torch.tensor([r for _, r in prompt_assignment(["x", "y"] * 8, 1, 42)]).bool()
    losses = [divergence(s, [torch.where(bit[:, None], b, a)], pb_run).sum() for bit in (routes, ~routes)]
    grad = torch.autograd.grad(actual.sum(), s)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(terms[2], s)[0], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(grad, torch.autograd.grad(sum(losses) / 2, s)[0])
    assert grad.scatter(-1, ids, 0).count_nonzero() == 0


@pytest.mark.parametrize("run", TOP32_RUNS)
def test_teacher_profile_with_recomputation(tmp_path, monkeypatch, run):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            self.recorded = True

        def elapsed_time(self, end):
            assert self.recorded and end.recorded
            return 1.25

    cuda = SimpleNamespace(
        Event=Event,
        current_stream=lambda: SimpleNamespace(synchronize=lambda: None),
        reset_peak_memory_stats=lambda: None,
        max_memory_allocated=lambda: 42,
        max_memory_reserved=lambda: 70,
    )
    monkeypatch.setattr(teacher_profile, "torch", SimpleNamespace(cuda=cuda))
    cfg = Qwen2Config(
        vocab_size=70,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    models = [Qwen2ForCausalLM(cfg) for _ in range(2)]
    teachers = LocalTeachers(models, run, chunk_size=2)
    profile = teachers.profile = teacher_profile.TeacherProfile(tmp_path, models)

    def nested(*rows):
        return torch.nested.nested_tensor(list(map(torch.tensor, rows)), layout=torch.jagged)

    predictions = torch.randn(9, 70, requires_grad=True)
    both = run.schedule == "smopd"
    routes = torch.tensor([2, 2] if both else [0, 1])
    profile.start(0, 1)
    total = teachers.loss_sum(predictions, nested([1, 2, 3, 4], [1, 2, 3, 4, 5]), nested([1, 0], [1, 1]), routes)
    before = profile.row["head_tokens"]
    total.backward()
    metrics = profile.finish(2)
    assert metrics["teacher_profile/teacher_tokens"].aggregate() == 2 * profile.row["teacher_tokens"]
    row = json.loads((tmp_path / "rank_1.jsonl").read_text())
    assert (row["rank"], row["step"], row["teacher_rows"]) == (1, 1, 4 if both else 2)
    assert row["teacher_tokens"] == (18 if both else 9)
    assert row["padded_teacher_tokens"] == (20 if both else 9)
    assert row["supervised_tokens"] == before == (6 if both else 3)
    assert row["head_tokens"] == before * 2
    assert row["max_teacher_logits_bytes"] == 2 * 70 * 4 * (2 if both else 1)
    assert row["encoder_ms"] == 1.25 * (1 if both else 2)
    assert row["head_ms"] == 5 and row["teacher_weight_bytes"] > 0


def test_study_and_restart(tmp_path, monkeypatch):
    events = []

    def weights(path):
        write_json(path / "config.json", dict(model_type="qwen2", hidden_size=2048, num_hidden_layers=36))
        (path / "model.safetensors").write_bytes(b"ok")
        return path

    def restore(folder, sources):
        assert sources == pb.SOURCES["3b"]
        write_json(folder / "sources.json", sources)
        return {role: weights(folder / role) for role in sources}

    def refs(api, names, previous):
        assert names == phase2.FULL and all(len(phase1.STUDENTS[n][1]) == 40 for n in names)
        return {n: dict(name=n) for n in names}

    def fake_run(cmd, env, check, **kwargs):
        assert check and "HF_TOKEN" not in env and "WANDB_API_KEY" not in env
        if cmd[2] == "cmopd.evaluate":
            folder = cmd[6]
            events.append(("evaluate", folder.name))
            for bench in scale.BENCHES:
                write_json(folder / bench / "metrics.json", {bench + "/metric": 1.0})
                write_json(
                    folder / bench / "scores.json",
                    [dict(id="q", category="call", benchmark=bench, scores=[{"ok": True}] * 9)],
                )
            return
        assert cmd[2] == "verl.trainer.main_ppo"
        opts = {k: json.loads(v) for k, v in (s.split("=", 1) for s in cmd[3:])}
        out = Path(opts["trainer.default_local_dir"])
        steps = opts["trainer.total_training_steps"]
        count = opts["data.train_batch_size"] * 8
        events.append((steps, out.name))
        assert opts["trainer.n_gpus_per_node"] == 2 and opts["actor_rollout_ref.rollout.n"] == 8
        assert opts["trainer.save_freq"] == steps and opts["trainer.test_freq"] == steps
        prefix = "+actor_rollout_ref.actor.cmopd."
        assert prefix + "replay_dir" not in opts
        assert opts.get(prefix + "prompt_balanced", False) == (out.name == phase2.PB)
        folder = Path(opts[prefix + "profile_dir"])
        folder.mkdir(parents=True)
        factor = 2 if out.name == phase2.SIM else 1
        row = dict(
            sequences=count // 2,
            input_tokens=1000,
            response_tokens=200,
            teacher_rows=count * factor // 2,
            teacher_tokens=1000 * factor,
            padded_teacher_tokens=1100 * factor,
            supervised_tokens=200 * factor,
            head_tokens=400 * factor,
            encoder_ms=80 * factor,
            head_ms=20 * factor,
            teacher_weight_bytes=100,
            actor_peak_bytes=2048,
            actor_reserved_bytes=4096,
            max_teacher_logits_bytes=20 * factor,
        )
        for rank in range(2):
            (folder / f"rank_{rank}.jsonl").write_text(
                "".join(json.dumps(dict(row, rank=rank, step=i + 1)) + "\n" for i in range(steps))
            )
        data = {"timing_s/update_actor": 2, "timing_s/step": 4, "actor/cmopd_kl": 0.5}
        for role in ("accuracy", "format"):
            data[f"actor/{role}_teacher_rows"] = count * factor // 2
            data[f"actor/{role}_teacher_tokens"] = 200 * factor
        (out / "metrics.jsonl").write_text(
            "".join(json.dumps(dict(step=i + 1, data=data)) + "\n" for i in range(steps))
        )
        weights(export_path(out.parent, out.name, steps))

    monkeypatch.setattr(extend, "restore", restore)
    monkeypatch.setattr(phase1, "resolve_students", refs)
    monkeypatch.setattr(phase1, "download_student", lambda folder, *args: weights(folder))
    monkeypatch.setattr(phase2, "prepare", lambda directory: None)
    monkeypatch.setattr(phase2.api_bank, "tasks", lambda directory: None)
    monkeypatch.setattr(phase2.subprocess, "run", fake_run)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "B200")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    for _ in range(2):
        monkeypatch.setenv("HF_TOKEN", "secret")
        phase2.main(["all", "--no-wandb", "--output", str(tmp_path)])
    assert events == [
        (event, n) for steps in (2, 150) for n in (phase2.SIM, phase2.PB) for event in (steps, "evaluate")
    ] + [("evaluate", n) for n in phase2.FULL]
    root = tmp_path / "phase2/3b/study/seed_42"
    assert json.loads((root / "completed.json").read_text())["evaluations"] == 12
    assert set(json.loads((root / "paired.json").read_text())) == {f"{a}_minus_{b}" for a, b in phase2.CONTRASTS}
    with (root / "efficiency.csv").open() as f:
        rows = {r["metric"]: r for r in csv.DictReader(f)}
    assert float(rows["teacher_gpu_s"]["smopd"]) == pytest.approx(60)
    assert float(rows["teacher_gpu_s"]["pb_reduction_pct"]) == pytest.approx(50)
    with tarfile.open(tmp_path / "phase2-results.tar.gz") as bundle:
        names = bundle.getnames()
        assert sum(name.endswith("metrics.json") for name in names) == 12
        assert not any("safetensors" in n or "wandb" in n for n in names)
    (root / phase2.PB / "profile/rank_1.jsonl").write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        phase2.main(["all", "--no-wandb", "--output", str(tmp_path)])
