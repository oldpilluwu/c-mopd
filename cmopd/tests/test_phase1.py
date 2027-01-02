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
import itertools
import json
import tarfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cmopd import phase1
from cmopd import phase1_loss as loss
from cmopd import phase1_stats as stats


def test_all_reference_gradients():
    rng = torch.Generator().manual_seed(103)
    p, a, b = torch.randn(3, 4, 91, generator=rng, dtype=torch.float64)
    p.requires_grad_()
    names = []
    for name, terms, mass in loss.losses(p, a, b):
        names.append(name)
        assert ((mass > 0) & (mass < 4 + 1e-9)).all()
        x, y, z = [torch.autograd.grad(t, p, retain_graph=True)[0] for t in terms]
        torch.testing.assert_close((x + y) / 2, z, rtol=1e-10, atol=1e-12)
        if name == "reverse_full":
            q = p.softmax(-1)
            expected = (q * (q.log() - ((a + b) * 0.5).log_softmax(-1))).sum()
            torch.testing.assert_close(terms[-1], expected)
        if name.startswith("forward_teacher"):
            k = int(name.split("_")[-1])

            def sparse(v, k=k):
                top, ids = v.topk(k)
                return torch.zeros_like(v).scatter(-1, ids, top.softmax(-1))

            target = (sparse(a) + sparse(b)) / 2
            expected = torch.nn.functional.kl_div(p.log_softmax(-1), target, reduction="sum")
            torch.testing.assert_close(terms[-1], expected)
        if "_student_" in name:
            k = int(name.split("_")[-1])
            assert (z != 0).sum() <= 4 * k
            if name.startswith("forward"):
                ids = p.topk(k).indices
                q = (a.gather(-1, ids).softmax(-1) + b.gather(-1, ids).softmax(-1)) / 2
                expected = torch.nn.functional.kl_div(p.gather(-1, ids).log_softmax(-1), q, reduction="sum")
                torch.testing.assert_close(terms[-1], expected)
    assert names == loss.objectives() and len(names) == 14


def test_exhaustive_assignments_and_redraw_error():
    rng = np.random.default_rng(92)
    g = rng.normal(size=(4, 3, 5))
    full = rng.normal(size=5)
    routes = stats.designs(np.array([4, 1, 2, 9]), 2, rng)
    assert len(routes) == 6
    for row in stats.diagnostics(g, full, routes):
        mode = row["route"]
        groups, signs = routes[mode]
        all_signs = np.array(list(itertools.product([1.0, -1.0], repeat=4)))
        if groups is not None:
            assert (signs[:, groups].sum(-1) == 0).all()
            all_signs = all_signs[(all_signs[:, groups].sum(-1) == 0).all(-1)]

        def direct(draws):
            return g[np.arange(4), (draws < 0).astype(int)].sum(1)

        vals = direct(all_signs)
        assert row["variance"] == pytest.approx(vals.var(0).sum())
        assert row["full_mse"] == pytest.approx(((vals - full) ** 2).sum(1).mean())
        assert row["measured_mse"] == pytest.approx(((direct(signs) - g[:, 2].sum(0)) ** 2).sum(1).mean())


def test_panels_and_design():
    prompts = [{"text": str(i)} for i in range(400)]
    batches = phase1.prompt_batches(prompts + prompts, prompts[32:40])
    flat = sum(batches, [])
    assert len(flat) == len(set(flat)) == 256 and min(flat) >= 40 and max(flat) < 400
    assert batches == phase1.prompt_batches(prompts, prompts[32:40])
    panels = list(stats.samples(32))
    for r in (2, 4, 8):
        main, *parts = [idx for _, n, _, idx in panels if n == r]
        assert len(main) == r * 32 and all(len(x) == 64 for x in parts)
        np.testing.assert_array_equal(np.concatenate(parts), main)
    assert len(set(phase1.STUDENTS.values())) == 5


def test_student_filter():
    prefix = phase1.STUDENTS["pb-forward-42"]

    def item(name):
        return SimpleNamespace(rfilename=name, size=1, lfs=SimpleNamespace(sha256="a" * 64))

    info = SimpleNamespace(
        sha=phase1.REVISION,
        siblings=[
            item(prefix + "/" + name)
            for name in [
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "model.safetensors",
                "other/model.safetensors",
                "other.bin",
                "../bad.safetensors",
            ]
        ]
        + [item("model.safetensors")],
    )
    assert len(phase1.student_files(info, prefix)) == 4
    info.sha = "main"
    with pytest.raises(ValueError):
        phase1.student_files(info, prefix)


@pytest.mark.parametrize("world", [1, 2])
def test_scheduling_resume(tmp_path, monkeypatch, world):
    jobs = phase1.tasks(tmp_path, "base", "hash")
    seen = []

    def spawn(worker, args, nprocs, join):
        assert nprocs == args[0] == world
        for i in range(nprocs):
            for p, t in args[1][i::nprocs]:
                stats.save_report(p, t, [dict(v=1)] * (22 * 14 * 6))
                seen.append(phase1.group_seed(t, 0))
        return SimpleNamespace(join=lambda timeout: True, processes=[])

    monkeypatch.setattr(torch.multiprocessing, "spawn", spawn)
    for _ in range(2):
        phase1.execute(jobs, {}, [], 1, world, stats.read_report)
    assert len(seen) == len(set(seen)) == 16
    with pytest.raises(ValueError):
        stats.read_report(jobs[0][0], dict(jobs[0][1], batch=7))


def test_real_qwen_group_and_reporting(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from transformers.tokenization_utils_base import BatchEncoding

    config = Qwen2Config(
        vocab_size=81,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=8,
        num_attention_heads=2,
        num_key_value_heads=2,
        eos_token_id=2,
        pad_token_id=0,
        bos_token_id=1,
    )
    torch.manual_seed(817)
    student, a, b = [Qwen2ForCausalLM(config).requires_grad_(False).eval() for _ in range(3)]
    tokenizer = SimpleNamespace(
        pad_token_id=0,
        apply_chat_template=lambda *args, **kw: BatchEncoding(
            {"input_ids": torch.tensor([[1, 6, 7]]), "attention_mask": torch.ones((1, 3), dtype=torch.long)}
        ),
    )
    params, blocks = loss.parameters(student)
    assert len(params) == 13
    jobs = phase1.tasks(tmp_path, "base", "test", True)[:1]
    path, identity = jobs[0]
    phase1.process_batch(student, [a, b], tokenizer, "cpu", params, blocks, [[], []], path, identity, 2)
    rows = stats.read_report(path, identity)
    assert len(rows) == 3 * 14 * 5 * 6
    assert max(x["matched_bias_sq"] for x in rows) < 1e-9
    assert any(x["truncation_sq"] > 0 for x in rows)
    assert all(x["truncation_sq"] < 1e-16 for x in rows if x["objective"].endswith("_full"))
    stats.consolidate(tmp_path, jobs)
    with (tmp_path / "summary.csv").open() as f:
        assert len(list(csv.DictReader(f))) == len(rows)
    assert json.loads((tmp_path / "completed.json").read_text())["reports"] == 1
    (tmp_path / "design.json").write_text("{}")
    phase1.archive(tmp_path, jobs)
    with tarfile.open(tmp_path.parent / "phase1-results.tar.gz") as result:
        assert len(result.getnames()) == 5
        assert all("partial" not in item for item in result.getnames())


def test_study_size_and_recovery(tmp_path, monkeypatch):
    import wandb

    rng = np.random.default_rng(18)
    g = rng.normal(size=(256, 14, 3, 8))
    masses = np.ones((256, 14, 2))
    lengths = np.ones(256, dtype=int)
    stats_rows = list(stats.analyze(g, masses, lengths, dict(early=2, middle=2, late=2, final=2), 123))
    assert len(stats_rows) == 1848
    path, task = phase1.tasks(tmp_path, "base", "test")[0]
    source = tmp_path / "source" / path.name
    stats.save_report(source, task, stats_rows)

    def download(root, replace):
        dest = tmp_path / "recovery" / path.name
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(source.read_bytes())
        return dest.open("rb")

    run = SimpleNamespace(
        files=lambda: [SimpleNamespace(name=path.name, download=download), SimpleNamespace(name="../anything")]
    )
    monkeypatch.setattr(wandb, "Api", lambda: SimpleNamespace(run=lambda tag: run))
    with pytest.raises(ValueError):
        phase1.recover("run", tmp_path, {path.name: dict(task, design="wrong")})
    assert not path.exists()
    phase1.recover("run", tmp_path, {path.name: task})
    assert stats.read_report(path, task) == stats_rows
    stats.consolidate(tmp_path, [(path, task)])
    assert json.loads((tmp_path / "completed.json").read_text())["summary_rows"] == 1512
