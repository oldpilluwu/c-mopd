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

import csv
import json
import tarfile
from pathlib import Path

import pytest
import torch

from cmopd import extend, extension_report, restore, scale, two
from cmopd.experiments import LOGIT_REVERSE, STUDENT_REVERSE_RUNS
from cmopd.run import export_path


def test_pod_sources(tmp_path, monkeypatch):
    for key in ("CMOPD_HF_OWNER", "CMOPD_3B_FORMAT_REPO", "CMOPD_3B_ACCURACY_REPO", "CMOPD_3B_ACCURACY_REVISION"):
        monkeypatch.delenv(key, raising=False)
    old = tmp_path / "two-teacher-3b"
    restore.write_json(old / "models/sources.json", {"base": {"repo": scale.BASE, "revision": "original"}})
    receipt = old / "study/seed_42/teacher_accuracy_gdpo/hf_upload.json"
    restore.write_json(receipt, {"repo_id": "owner/accuracy", "revision": "pinned"})
    refs = extend.sources(tmp_path, "3b")
    assert refs["base"] == (scale.BASE, "original")
    assert refs["accuracy"] == ("owner/accuracy", "pinned")
    assert refs["format"][0] == "oldpilluwu/c-mopd-3b-teacher-format-seed-42"
    assert extend.sources(tmp_path, "1.5b")["accuracy"][0] == "oldpilluwu/c-mopd-teacher-accuracy-seed-42"


def test_extension_on_two_gpus(tmp_path, monkeypatch):
    directory = tmp_path / "extension"
    jobs, probes, evals, downloads = [], [], [], []

    def weights(path):
        large = "3b" in path.parts
        restore.write_json(
            path / "config.json",
            dict(model_type="qwen2", hidden_size=2048 if large else 1536, num_hidden_layers=36 if large else 28),
        )
        (path / "model.safetensors").write_bytes(b"fake")

    def download(path, sources):
        downloads.append(path.parent.name)
        assert sources["base"][0] == (scale.BASE if path.parent.name == "3b" else restore.BASE)
        paths = {role: path / role for role in restore.ROLES}
        for folder in paths.values():
            weights(folder)
        return paths

    def launch(cmd, env, check, **kwargs):
        assert check and env["NCCL_NVLS_ENABLE"] == "0"
        assert "HF_TOKEN" not in env and "WANDB_API_KEY" not in env
        if cmd[2] == "verl.trainer.main_ppo":
            cfg = {k: json.loads(v) for k, v in (x.split("=", 1) for x in cmd[3:])}
            out = Path(cfg["trainer.default_local_dir"])
            size = out.parents[2].name
            seed = cfg["data.seed"]
            steps = cfg["trainer.total_training_steps"]
            assert out.parent.name == f"seed_{seed}"
            assert cfg["trainer.n_gpus_per_node"] == 2
            assert cfg["actor_rollout_ref.rollout.seed"] == seed
            assert cfg["actor_rollout_ref.actor.checkpoint.save_contents"] == ["hf_model"]
            assert cfg["+ray_kwargs.ray_init.runtime_env.env_vars.NCCL_NVLS_ENABLE"] == "0"
            jobs.append((size, seed, steps, out.name))
            prefix = "+actor_rollout_ref.actor.cmopd."
            if out.name != "baseline_balanced_gdpo":
                assert cfg[prefix + "seed"] == seed
                for role in ("accuracy", "format"):
                    assert Path(cfg[prefix + role + "_path"]) == directory / size / "models" / role
            if out.name == LOGIT_REVERSE.name:
                assert prefix + "replay_dir" in cfg
            if prefix + "replay_dir" in cfg:
                for step in range(0, steps, 50):
                    restore.write_json(out / f"replay/step_{step}/comparison.json", {})
            for step in [2] if steps == 2 else [50, 100, 150]:
                weights(export_path(out.parent, out.name, step))
        elif cmd[2] == "torch.distributed.run":
            out = cmd[cmd.index("cmopd.probe") + 4]
            assert "--nproc-per-node=2" in cmd
            probes.append(out)
            restore.write_json(out / "report.json", {})
        else:
            assert cmd[2] == "cmopd.evaluate" and env["CUDA_VISIBLE_DEVICES"] in ("2", "3")
            for bench in scale.BENCHES:
                folder = cmd[6] / bench
                evals.append(folder)
                restore.write_json(folder / "metrics.json", {f"{bench}/test": 0})
                restore.write_json(
                    folder / "scores.json", [dict(id="x", category="call", benchmark=bench, scores=[{"ok": True}] * 9)]
                )

    monkeypatch.setattr(extend, "restore", download)
    monkeypatch.setattr(extend, "prepare", lambda _: None)
    monkeypatch.setattr(extend.api_bank, "tasks", lambda _: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.delenv("NCCL_NVLS_ENABLE", raising=False)
    monkeypatch.setenv("HF_TOKEN", "fake")
    monkeypatch.setenv("WANDB_API_KEY", "fake")
    monkeypatch.setattr(two.subprocess, "run", launch)
    monkeypatch.setattr(extension_report.scale_compare, "load", lambda *a: {"x": ("call", 42, [1, 0, 1])})
    monkeypatch.setattr(extension_report, "METRICS", (("rlla", "joint"),))
    old = tmp_path / "two-teacher-3b/study/seed_42/eval"
    for run in scale.STUDENTS:
        restore.write_json(old / run.name / "rlla/scores.json", [])
    for _ in range(2):
        extend.main(["all", "--output", str(tmp_path), "--no-wandb"])
    assert downloads == ["3b", "1.5b"] * 2
    assert jobs[:2] == [(size, 42, 2, LOGIT_REVERSE.name) for size in ("3b", "1.5b")]
    assert jobs[2:] == [
        ("3b", 42, 150, LOGIT_REVERSE.name),
        *(("3b", 43, 150, r.name) for r in (*scale.STUDENTS, LOGIT_REVERSE)),
        *(("1.5b", 42, 150, r.name) for r in (*STUDENT_REVERSE_RUNS, LOGIT_REVERSE)),
    ]
    assert len(probes) == len(set(probes)) == 37
    assert len(evals) == len(set(evals)) == 39
    assert len(list(directory.glob("*/study/*/*/replay/*/comparison.json"))) == 27
    assert len(list(csv.DictReader((directory / "seeds_3b.csv").open()))) == 33
    with tarfile.open(tmp_path / "extension-results.tar.gz") as tar:
        files = tar.getnames()
        assert sum(p.endswith("/completed") for p in files) == 11
        assert not any("smoke" in p or "safetensors" in p for p in files)
    uploads = []
    monkeypatch.setattr(extend, "hub_client", lambda: (None, "owner"))
    monkeypatch.setattr(extend, "upload_export", lambda api, repo, *a: uploads.append(repo))
    extend.main(["upload", "--output", str(tmp_path)])
    assert len(set(uploads)) == 11
    assert sum("c-mopd-3b-" in name for name in uploads) == 8
    assert not any("teacher" in name for name in uploads)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    with pytest.raises(ValueError, match="Training design changed"):
        extend.main(["all", "--output", str(tmp_path), "--no-wandb"])
