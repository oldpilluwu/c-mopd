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
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from cmopd import bfcl, restore, scale, scale_compare, two
from cmopd.distill import divergence
from cmopd.experiments import assignment
from cmopd.run import ROOT, export_path, overrides


def weights(path, layers=36):
    restore.write_json(path / "config.json", {"model_type": "qwen2", "hidden_size": 2048, "num_hidden_layers": layers})
    (path / "model.safetensors").write_bytes(b"model")


def test_base_only(tmp_path, monkeypatch):
    calls = []

    def info(repo, revision, files_metadata):
        calls.append((repo, revision))
        names = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
        return SimpleNamespace(sha="revision", siblings=[SimpleNamespace(rfilename=n, size=5, lfs=None) for n in names])

    monkeypatch.setenv("CMOPD_BASE_REVISION", "old")
    monkeypatch.delenv("CMOPD_3B_BASE_REVISION", raising=False)
    api = SimpleNamespace(model_info=info)
    for _ in range(2):
        assert list(restore.resolve(api, tmp_path / "sources.json", base_only=scale.BASE)) == ["base"]
    assert calls == [(scale.BASE, "main"), (scale.BASE, "revision")]
    weights(tmp_path, 28)
    with pytest.raises(ValueError, match="3B"):
        scale.check_export(tmp_path)


@pytest.mark.parametrize("compact", [False, True])
def test_configs(tmp_path, compact):
    args = scale.configure(tmp_path, "all", 2, True, compact)
    assert args.group == "scale-3b-study-seed-42"
    assert args.teachers != two.configure(tmp_path, False, True).teachers
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        for run in scale.JOBS:
            cfg = compose(config_name="ppo_trainer", overrides=overrides(run, args))
            OmegaConf.resolve(cfg)
            actor = cfg.actor_rollout_ref.actor
            assert cfg.trainer.n_gpus_per_node == 2
            assert cfg.actor_rollout_ref.model.path == str(args.base)
            assert cfg.trainer.total_training_steps == 150
            assert list(cfg.algorithm.gdpo_reward_weights) == list(run.weights)
            assert actor.ppo_mini_batch_size == cfg.data.train_batch_size == 32
            assert cfg.actor_rollout_ref.rollout.n == 8
            assert actor.loss_agg_mode == "token-mean"
            assert ("optimizer" in actor.checkpoint.save_contents) != compact
            assert cfg.trainer.resume_mode == ("disable" if compact else "auto")
            if run.schedule:
                assert actor.cmopd.accuracy_path == str(args.teachers[0])
                assert actor.cmopd.format_path == str(args.teachers[1])
                assert ("replay_dir" in actor.cmopd) == (run.k is None or run in scale.STUDENT_REVERSE_RUNS)


@pytest.mark.parametrize("compact", [False, True])
def test_two_gpu_scale_and_resume(tmp_path, monkeypatch, compact):
    jobs = []
    probes = []
    evals = []
    directory = tmp_path / "two-teacher-3b"
    root = directory / "study/seed_42"

    def download(path, base_only):
        assert base_only == scale.BASE and path == directory / "models"
        weights(path / "base")

    nvls = "0" if compact else "2"

    def launch(cmd, env, check, **kw):
        assert env["NCCL_NVLS_ENABLE"] == nvls
        assert check and "HF_TOKEN" not in env and "WANDB_API_KEY" not in env
        if cmd[2] == "verl.trainer.main_ppo":
            config = {k: json.loads(v) for k, v in (o.split("=", 1) for o in cmd[3:])}
            out = Path(config["trainer.default_local_dir"])
            key = "+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_NVLS_ENABLE"
            assert config[key] == nvls
            assert key not in (out / "overrides.json").read_text()
            jobs.append(out.name)
            assert config["actor_rollout_ref.model.path"] == str(directory / "models/base")
            steps = config["trainer.total_training_steps"]
            for step in [2] if steps == 2 else [50, 100, 150]:
                path = export_path(out.parent, out.name, step)
                weights(path)
                if steps != 2 and not compact:
                    for rank in range(2):
                        (path.parent / f"optim_world_size_2_rank_{rank}.pt").write_bytes(b"optim")
        elif cmd[2] == "torch.distributed.run":
            assert "--nproc-per-node=2" in cmd
            out = cmd[cmd.index("cmopd.probe") + 4]
            i = cmd.index("--teachers")
            for teacher, run in zip(cmd[i + 1 : i + 3], scale.SPECIALISTS, strict=True):
                assert teacher == export_path(out.parent.parent, run.name, 2 if "--smoke" in cmd else 150)
            assert cmd[cmd.index("--matched-runs") + 1] == "smopd_forward_kl_top16_combined_renorm"
            assert "smopd_reverse_kl_top16_combined_renorm" not in cmd
            probes.append(out)
            restore.write_json(out / "report.json", {})
        else:
            assert cmd[2] == "cmopd.evaluate" and env["CUDA_VISIBLE_DEVICES"] in ("2", "3")
            for bench in cmd[7:]:
                if bench == "--smoke":
                    continue
                folder = cmd[6] / bench
                evals.append(folder)
                metrics = {f"{bench}/all/accuracy_reward/greedy": 1, f"{bench}/all/format/greedy": 1}
                restore.write_json(folder / "metrics.json", metrics)
                restore.write_json(
                    folder / "scores.json", [dict(id="1", benchmark=bench, category="call", scores=[{"ok": True}] * 9)]
                )

    monkeypatch.setattr(scale, "restore", download)
    monkeypatch.setattr(scale, "prepare", lambda path: None)
    monkeypatch.setattr(scale.api_bank, "tasks", lambda path: [])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    if compact:
        monkeypatch.setenv("NCCL_NVLS_ENABLE", "2")
        monkeypatch.delenv("NCCL_NVLS_ENABLE")
    else:
        monkeypatch.setenv("NCCL_NVLS_ENABLE", nvls)
    monkeypatch.setenv("HF_TOKEN", "fake")
    monkeypatch.setenv("WANDB_API_KEY", "fake")
    monkeypatch.setattr(two.subprocess, "run", launch)
    common = ["--output", str(tmp_path), "--no-wandb"]
    flags = ["--weights-only"] if compact else []
    scale.main(["all", *common, *flags])
    # Reuse finished jobs from both earlier manifests without scheduling the removed run.
    for legacy in (scale.TWO_TEACHER_RUNS, (*scale.TWO_TEACHER_RUNS, *scale.STUDENT_REVERSE_RUNS)):
        for split in ("smoke", "study"):
            path = directory / split / "seed_42/design.json"
            design = json.loads(path.read_text())
            design["jobs"] = [r.name for r in (*scale.SPECIALISTS, *legacy)]
            restore.write_json(path, design)
        scale.main(["all", *common, *flags])
    for mode in ("probe", "eval"):
        scale.main([mode, *common, *flags])
    removed = "smopd_reverse_kl_top16_combined_renorm"
    assert jobs == [r.name for r in scale.JOBS] * 2
    assert removed not in jobs and len(jobs) == 16
    assert len(probes) == 6 + 16
    assert len(set(evals)) == len(evals) == 2 * 9 * 3
    assert len(list(root.glob("eval/*/*/metrics.json"))) == 27
    pairs = json.loads((root / "paired.json").read_text())
    assert "rollout_balanced_reverse_kl_top16_minus_smopd_reverse_kl_top16" in pairs
    assert all(removed not in name for name in pairs)
    assert removed not in (root / "comparison.csv").read_text()
    assert (root / "comparison.csv").is_file()
    with pytest.raises(ValueError, match="Training design changed"):
        scale.main(["train", *common, *([] if compact else ["--weights-only"])])

    uploads = []
    monkeypatch.setattr(scale, "hub_client", lambda: (None, "owner"))
    monkeypatch.setattr(scale, "upload_export", lambda api, repo, *args: uploads.append(repo))
    scale.main(["upload", *common])
    assert len(set(uploads)) == 8 and all(repo.startswith("owner/c-mopd-3b-") for repo in uploads)


def test_paired_change_and_bfcl_weights(monkeypatch):
    def mock_load(folder, model, bench, field):
        return {
            category: (
                category,
                42,
                [int(folder == "large" and model == scale_compare.ROUTED and category == "simple_java")] * 3,
            )
            for category in bfcl.COUNTS
        }

    monkeypatch.setattr(scale_compare, "load", mock_load)
    rows = list(scale_compare.compare("small", "large", "bfcl-v4", "ast", repeats=10))
    assert len(rows) == 3
    for row in rows:
        assert row["gap_1_5b"] == 0
        assert row["gap_3b"] == pytest.approx(1 / 24)
        assert row["low95"] == row["high95"] == row["gap_change"]


def test_unmatched_prompts(tmp_path):
    for directory in (tmp_path / "a", tmp_path / "b"):
        for model in (scale_compare.FULL, scale_compare.ROUTED):
            rows = [
                dict(id=str(k), benchmark="rlla", category="call", first_sample_seed=k, scores=[dict(joint=True)] * 9)
                for k in range(71)
            ]
            if directory.name == "b" and model == scale_compare.ROUTED:
                rows[0]["first_sample_seed"] = 99
            restore.write_json(directory / "eval" / model / "rlla/scores.json", rows)
    with pytest.raises(ValueError, match="sampling seeds"):
        list(scale_compare.compare(tmp_path / "a", tmp_path / "b", "rlla", "joint"))


@pytest.mark.parametrize("run", scale.STUDENT_REVERSE_RUNS, ids=lambda r: r.name)
def test_student_reverse_support_and_gradient(run):
    # Deliberately put the teacher peaks outside the student's top 16.
    torch.manual_seed(74)
    student = torch.randn(4, 40)
    student[:, :16] += 10
    student.requires_grad_()
    teachers = torch.randn(2, 4, 40)
    teachers[0, :, 16:] += 6
    teachers[1, :, 16:] += 3
    teachers.requires_grad_()
    routes = assignment(run.schedule, 4, 0, 42)
    ids = student.detach().topk(16).indices
    assert not (ids >= 16).any()
    p = student.gather(-1, ids).softmax(-1)
    probabilities = teachers.detach().softmax(-1)
    if run.schedule == "smopd":
        assert routes == [2] * 4
        target = probabilities.mean(0)
        actual = divergence(student, list(teachers.unbind()), run)
    else:
        assert sorted(routes) == [0, 0, 1, 1]
        target = probabilities[routes, torch.arange(4)]
        actual = divergence(student, [teachers[routes, torch.arange(4)]], run)
    q = target.gather(-1, ids)
    q = q / q.sum(-1, keepdim=True)
    expected = (p * (p.log() - q.log())).sum(-1)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    torch.testing.assert_close(student.grad, torch.autograd.grad(expected.sum(), student)[0])
    assert not student.grad[:, 16:].count_nonzero()
    assert teachers.grad is None
