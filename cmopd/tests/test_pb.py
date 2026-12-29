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
import hashlib
import itertools
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from cmopd import extend, pb, probe, scale, two
from cmopd.distill import divergence
from cmopd.experiments import EXPERIMENTS, LOGIT_REVERSE, PROMPT_RUNS, prompt_assignment
from cmopd.restore import write_json
from cmopd.run import export_path
from cmopd.variance import prompt_variance
from cmopd.worker import ColocatedLoss
from verl.utils.tensor import tensordict_utils as tu


def test_prompt_routes_survive_sharding_and_shuffle():
    uids = [f"group{i}" for i in range(32)] * 8
    tags = prompt_assignment(uids, 7, 42)
    assert tags == prompt_assignment([f"other{x}" for x in uids], 7, 42)
    assert tags != prompt_assignment(uids, 8, 42)
    assert tags != prompt_assignment(uids, 7, 43)
    assert len({tuple(r for g, r in tags if g == i) for i in range(32)}) > 1
    data = TensorDict({"cmopd_prompt": torch.tensor(tags), "row": torch.arange(256)}, batch_size=[256])
    found = {}
    for rank, shard in enumerate(data.chunk(2)):
        worker = SimpleNamespace(experiment=PROMPT_RUNS[0], seed=42)
        batch = next(iter(tu.make_iterator(shard, 128, 1, seed=rank, dataloader_kwargs={"shuffle": True})))
        ColocatedLoss.assign_teachers(worker, batch, 7, rank, 2)
        found.update(zip(batch["row"].tolist(), batch["cmopd_route"].tolist(), strict=True))
    assert [found[i] for i in range(256)] == [r for _, r in tags]
    assert all(sum(found[i] for i in range(j, 256, 32)) == 4 for j in range(32))
    with pytest.raises(ValueError, match="responses per prompt"):
        prompt_assignment(uids[:-1], 0, 42)
    with pytest.raises(ValueError, match="prompt assignments"):
        ColocatedLoss.assign_teachers(worker, data.exclude("cmopd_prompt"), 0, 0, 1)


@pytest.mark.parametrize("values", [[1, 1, -1, -1], [1, -1, 1, -1], [1, 2, 3, 4], [1, 1, 1, 1]])
def test_prompt_moments_against_exhaustive_routes(values):
    d = torch.tensor(values, dtype=torch.double)[:, None]
    moments = prompt_variance(d, 2)
    all_routes = torch.tensor([r for r in itertools.product((-1, 1), repeat=4) if sum(r) == 0], dtype=torch.double)
    grouped = all_routes[all_routes[:, :2].sum(1) == 0]
    v = (grouped @ d).square().mean().item()
    global_var = (all_routes @ d).square().mean().item()
    assert moments["variance"] == pytest.approx(v)
    if global_var:
        assert moments["reduction"] == pytest.approx(1 - v / global_var)
        assert (moments["between_share"] > moments["threshold"]) == (v < global_var)
    else:
        assert moments["reduction"] is None


@pytest.mark.parametrize("run", PROMPT_RUNS)
def test_complementary_gradient_matches_reference(run):
    torch.set_num_threads(1)
    student = torch.randn(16, 40, requires_grad=True)
    teachers = [torch.randn_like(student) for _ in range(2)]
    ref = LOGIT_REVERSE if run.reverse else EXPERIMENTS["smopd_forward_kl_full_vocab"]
    mask = torch.tensor([r for _, r in prompt_assignment(["a", "b"] * 8, 0, 42)]).bool()
    target = divergence(student, teachers, ref).sum()
    losses = [divergence(student, [torch.where(select[:, None], *teachers)], run).sum() for select in (mask, ~mask)]
    torch.testing.assert_close(
        torch.autograd.grad(sum(losses) / 2, student)[0], torch.autograd.grad(target, student)[0]
    )


def test_pb_study_and_resume(tmp_path, monkeypatch):
    jobs, events, restored = [], [], []

    def weights(folder):
        size = (2048, 36) if "3b" in folder.parts else (1536, 28)
        write_json(folder / "config.json", dict(model_type="qwen2", hidden_size=size[0], num_hidden_layers=size[1]))
        (folder / "model.safetensors").write_bytes(b"weights")

    def download(directory, sources):
        restored.append(directory.parent.name)
        assert sources == pb.SOURCES[restored[-1]]
        assert all(len(rev) == 40 for _, rev in sources.values())
        assert all("teacher-" in sources[k][0] and sources[k][0].endswith("seed-42") for k in ("accuracy", "format"))
        for role in sources:
            weights(directory / role)
        return {role: directory / role for role in sources}

    def tensors(folder):
        for rank in range(2):
            (folder / f"rank_{rank}.pt").write_bytes(b"tensor")

    def launch(cmd, env, check, **kwargs):
        assert check and env["NCCL_NVLS_ENABLE"] == "0"
        assert "HF_TOKEN" not in env and "WANDB_API_KEY" not in env
        if cmd[2] == "verl.trainer.main_ppo":
            cfg = {k: json.loads(v) for k, v in (x.split("=", 1) for x in cmd[3:])}
            out = Path(cfg["trainer.default_local_dir"])
            steps = cfg["trainer.total_training_steps"]
            jobs.append((out.parents[2].name, cfg["data.seed"], steps, out.name))
            events.append(("train", out.name))
            assert cfg["trainer.n_gpus_per_node"] == 2 and cfg["actor_rollout_ref.rollout.n"] == 8
            assert cfg["+actor_rollout_ref.actor.cmopd.prompt_balanced"]
            assert cfg["actor_rollout_ref.actor.loss_agg_mode"] == "token-mean"
            assert cfg["trainer.logger"] == ["console", "file"]
            for step in range(0, steps, 50):
                folder = Path(cfg["+actor_rollout_ref.actor.cmopd.replay_dir"]) / f"step_{step}"
                gaps = {k: dict(relative_gap=0.2) for k in ("raw", "clipped", "adamw_delta")}
                pair = dict(single=gaps, complement=gaps, **gaps)
                write_json(folder / "comparison.json", dict(prompt_balanced=pair, **pair))
                tensors(folder)
            for step in [2] if steps == 2 else [50, 100, 150]:
                weights(export_path(out.parent, out.name, step))
        elif cmd[2] == "torch.distributed.run":
            folder = cmd[cmd.index("cmopd.probe") + 4]
            assert "--nproc-per-node=2" in cmd
            moments = dict(variance=1, between_share=0.5, threshold=0.12, reduction=0.4)
            write_json(
                folder / "report.json", dict.fromkeys(probe.OBJECTIVES, dict(balanced=moments, prompt_balanced=moments))
            )
            tensors(folder)
        else:
            assert cmd[2] == "cmopd.evaluate" and cmd[7:10] == list(scale.BENCHES)
            events.append(("eval", cmd[6].name))
            for benchmark in scale.BENCHES:
                folder = cmd[6] / benchmark
                write_json(folder / "metrics.json", {f"{benchmark}/ok": 1})
                write_json(
                    folder / "scores.json",
                    [dict(benchmark=benchmark, category="call", id="q", scores=[{"ok": True}] * 9)],
                )

    monkeypatch.setattr(extend, "restore", download)
    monkeypatch.setattr(pb, "prepare", lambda _: None)
    monkeypatch.setattr(pb.api_bank, "tasks", lambda _: None)
    monkeypatch.setattr(two.subprocess, "run", launch)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.delenv("NCCL_NVLS_ENABLE", raising=False)
    for _ in range(2):
        monkeypatch.setenv("HF_TOKEN", "fake")
        pb.main(["all", "--no-wandb", "--output", str(tmp_path)])
    assert restored == ["1.5b", "3b"] * 2
    assert len(jobs) == 10 and jobs[0][2] == jobs[1][2] == 2
    assert jobs[2:] == [(s, seed, 150, r.name) for s in ("1.5b", "3b") for seed in (42, 43) for r in PROMPT_RUNS]
    assert events == [(event, name) for *_, name in jobs for event in ("train", "eval")]
    with tarfile.open(tmp_path / "pb-results.tar.gz") as tar:
        names = tar.getnames()
        for suffix, count in [("/completed", 8), ("/comparison.json", 24), ("/report.json", 28), ("/metrics.json", 24)]:
            assert sum(p.endswith(suffix) for p in names) == count
        assert not any("smoke" in p or p.endswith((".pt", ".safetensors")) for p in names)
    archives = list(tmp_path.glob("*-tensors.tar"))
    assert len(archives) == 4
    for archive in archives:
        with tarfile.open(archive) as tar:
            assert len(tar.getnames()) == 26
        assert (
            archive.with_suffix(".tar.sha256").read_text().split()[0]
            == hashlib.sha256(archive.read_bytes()).hexdigest()
        )
    for name, count in (("variance", 56), ("replays", 144), ("scores", 24)):
        with (tmp_path / f"pb/{name}.csv").open() as stream:
            assert len(list(csv.DictReader(stream))) == count
