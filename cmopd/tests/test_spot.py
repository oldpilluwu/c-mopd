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

"""CPU end-to-end recovery tests with real encrypted files and a simulated Hub."""

import json
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
import pytest
import torch

from cmopd import extend, pb, scale, spot, two
from cmopd.restore import write_json
from cmopd.run import export_path
from cmopd.spot_store import INDEX, Store

PASSWORD = "unit test password for recovery"


class Hub:
    def __init__(self):
        self.files = {}
        self.head = "0" * 40
        self.commits = []
        self.downloads = []

    def whoami(self):
        return dict(name="oldpilluwu")

    def create_repo(self, repo, private, exist_ok):
        assert not private and exist_ok

    def repo_info(self, repo, **kwargs):
        files = [SimpleNamespace(rfilename=k, size=len(v), lfs=None) for k, v in self.files.items()]
        return SimpleNamespace(id=repo, private=False, sha=self.head, siblings=files)

    def create_commit(self, repo, operations, commit_message, parent_commit):
        if parent_commit != self.head:
            raise RuntimeError("stale writer")
        changes = {}
        for op in operations:
            with op.as_file() as f:
                changes[op.path_in_repo] = f.read()
        assert INDEX in changes
        self.files.update(changes)
        self.commits.append(commit_message)
        self.head = f"{len(self.commits):040x}"
        return SimpleNamespace(oid=self.head)

    def hf_hub_download(self, repo, name, revision, local_dir):
        assert revision == self.head
        self.downloads.append(name)
        target = Path(local_dir) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.files[name])
        return str(target)


def test_backup_integrity(tmp_path, monkeypatch):
    hub = Hub()
    monkeypatch.setattr("cmopd.spot_store.time.sleep", lambda _: None)
    store = Store(hub, "test/repo", tmp_path, PASSWORD)
    other = Store(hub, "test/repo", tmp_path, PASSWORD)
    secret = tmp_path / "rank_0.pt"
    secret.write_bytes(b"private example")
    store.save("probe", protected=[secret])
    assert all(b"private example" not in f for f in hub.files.values())
    with pytest.raises(RuntimeError, match="stale writer"):
        other.save("bad", [secret])
    with pytest.raises(RuntimeError, match="password"):
        Store(hub, "test/repo", tmp_path, PASSWORD + "x")
    secret.unlink()
    restored = Store(hub, "test/repo", tmp_path, PASSWORD)
    restored.fetch("probe")
    assert secret.read_bytes() == b"private example"
    hub.files["rank_0.pt.enc.bin"] = b"bad"
    with pytest.raises(ValueError, match="Corrupt"):
        restored.fetch("probe")
    with pytest.raises(RuntimeError, match="verification"):
        restored.verify("probe")
    with pytest.raises(ValueError, match="Unsafe"):
        restored.path("../escape")
    hub.files[INDEX] = hub.files[INDEX].replace(b"probe", b"bogus")
    with pytest.raises(RuntimeError, match="invalid index"):
        Store(hub, "test/repo", tmp_path, PASSWORD)


def test_spot_pipeline_on_fresh_pods(tmp_path, monkeypatch):
    hub = Hub()
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda token: hub)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(pb, "prepare", lambda _: None)
    monkeypatch.setattr(pb.api_bank, "tasks", lambda _: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    trained, evaluated, probes = [], [], []

    def weights(folder):
        write_json(folder / "config.json", {"model_type": "qwen2"})
        (folder / "model.safetensors").write_bytes(b"model")
        (folder / "unrelated.txt").write_bytes(b"private example")

    def download(parent, directory, size, local, refs):
        teachers = [directory / size / "models" / role for role in ("accuracy", "format")]
        for folder in teachers:
            weights(folder)
        return teachers

    def tensors(folder):
        for path in spot.tensors(folder):
            path.write_bytes(b"private example")

    class Training:
        def __init__(self, command, cwd, env):
            assert "HF_TOKEN" not in env and "PB_BACKUP_PASSWORD" not in env
            cfg = {k: json.loads(v) for k, v in (x.split("=", 1) for x in command[3:])}
            assert cfg["actor_rollout_ref.actor.checkpoint.save_contents"] == ["hf_model"]
            out = Path(cfg["trainer.default_local_dir"])
            trained.append(out.name)
            (out / "metrics.jsonl").write_text('{"step": 150}\n')
            for step in (0, 50, 100):
                folder = out / f"replay/step_{step}"
                gaps = {k: dict(relative_gap=0.2) for k in ("raw", "clipped", "adamw_delta")}
                pair = dict(single=gaps, complement=gaps, **gaps)
                write_json(folder / "comparison.json", dict(prompt_balanced=pair, **pair))
                tensors(folder)
                weights(export_path(out.parent, out.name, step + 50))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def poll(self):
            return 0

    def probe(args, name, student, students):
        folder = args.root / "probes" / name
        probes.append(name)
        if name != "base_0":
            assert (student / "model.safetensors").exists()
        if len(probes) == 3:
            raise InterruptedError("lost pod during intermediate probe")
        moments = dict(variance=1, between_share=0.5, threshold=0.12, reduction=0.4)
        obj = dict(balanced=moments, prompt_balanced=moments)
        write_json(folder / "report.json", {"smopd_forward_kl_full_vocab": obj, pb.LOGIT_REVERSE.name: obj})
        write_json(folder / "timing.json", {"seconds": 1})
        tensors(folder)

    def evaluate(args, models, benches):
        ((name, path),) = models.items()
        assert (path / "model.safetensors").is_file()
        (bench,) = benches
        if len(evaluated) == 4 and args.root.is_relative_to(tmp_path / "two"):
            raise InterruptedError("lost pod during evaluation")
        evaluated.append((name, bench))
        folder = args.root / "eval" / name / bench
        write_json(folder / "metrics.json", {f"{bench}/ok": 1})
        write_json(folder / "scores.json", [dict(benchmark=bench, category="call", id="q", scores=[{"ok": True}] * 9)])
        for f in ("decoding.json", "generations.jsonl", "tasks.json"):
            write_json(folder / f, ["private example"])

    monkeypatch.setattr(extend, "restore_models", download)
    monkeypatch.setattr(spot.subprocess, "Popen", Training)
    monkeypatch.setattr(two, "probe", probe)
    monkeypatch.setattr(two, "evaluate", evaluate)

    def launch(pod):
        monkeypatch.setenv("HF_TOKEN", "fake-token")
        monkeypatch.setenv("PB_BACKUP_PASSWORD", PASSWORD)
        pb.main(["all", "--no-wandb", "--public-backup", "--output", str(tmp_path / pod)])

    with pytest.raises(InterruptedError, match="intermediate"):
        launch("one")
    assert hub.commits[-1].endswith("_50")
    with pytest.raises(InterruptedError, match="evaluation"):
        launch("two")
    assert len(trained) == 3
    assert hub.commits[-1].endswith(scale.BENCHES[0])
    hub.downloads.clear()
    launch("three")
    assert len(trained) == 9 and len(evaluated) == 24
    assert sum(f.endswith(".safetensors") for f in hub.downloads) == 1
    assert sum(f.endswith(".safetensors") for f in hub.files) == 8
    assert sum(f.endswith("report.json") for f in hub.files) == 28
    assert sum(f.endswith("comparison.json") for f in hub.files) == 24
    assert sum(f.endswith("/metrics.json") for f in hub.files) == 24
    assert sum(f.endswith(".pt.enc.bin") for f in hub.files) == 104
    assert not any("global_step_50/" in k or "global_step_100/" in k or "optim_world" in k for k in hub.files)
    assert all(b"private example" not in v and PASSWORD.encode() not in v for v in hub.files.values())
    assert not list((tmp_path / "three").rglob("global_step_*"))
    assert hub.commits[-1] == "complete"
    assert len(hub.files["variance.csv"].splitlines()) == 57
    assert len(hub.files["replays.csv"].splitlines()) == 145
    n = len(hub.commits)
    launch("four")
    assert len(hub.commits) == n and (tmp_path / "four/pb-spot/scores.csv").exists()
