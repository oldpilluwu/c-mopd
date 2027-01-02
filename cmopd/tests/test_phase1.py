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
from pathlib import Path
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
    assert names == loss.objectives() and len(names) == 11
    assert not any(name.endswith("_8") for name in names)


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
    assert len(set(phase1.STUDENTS.values())) == 8
    assert all(name.startswith(("smopd-", "pb-")) for name in phase1.STUDENTS)
    jobs = [
        job for role in phase1.STUDENTS for job in phase1.tasks(Path("study"), role, "test", study=phase1.EXHAUSTIVE)
    ]
    assert len(jobs) == len({p for p, _ in jobs}) == 128
    for seed in (42, 43):
        assert "logit-fusion-reverse-kl-top16" in phase1.STUDENTS[f"smopd-reverse-{seed}"][0]


def test_focused_study_preserves_prompt_coverage_and_first_draw(tmp_path):
    assert phase1.FOCUSED.students == ("smopd-forward-42", "pb-forward-42", "smopd-reverse-42", "pb-reverse-42")
    passes = 0
    for role in phase1.FOCUSED.students:
        current = phase1.tasks(tmp_path, role, "test")
        original = phase1.tasks(tmp_path, role, "test", study=phase1.EXHAUSTIVE)
        assert len(current) == 8
        assert [t["batch"] for _, t in current] == list(range(8))
        assert all(t["direction"] == role.split("-")[1] for _, t in current)
        seeds = [phase1.group_seed(t, i) for _, t in current for i in range(32)]
        assert len(set(seeds)) == 256
        assert seeds == [phase1.group_seed(t, i) for _, t in original if t["repeat"] == 0 for i in range(32)]
        passes += sum(32 * 8 * 3 * len(loss.objectives(t["direction"])) for _, t in current)
    assert passes == 135168
    smoke = phase1.tasks(tmp_path, "base", "test", smoke=True)
    assert len(smoke) == 2 and all(t["direction"] == "both" for _, t in smoke)


@pytest.mark.parametrize(("mode", "count"), [("forward", 7), ("reverse", 4)])
def test_direction_matches_combined_with_ties(mode, count):
    torch.manual_seed(12)
    pred = torch.zeros(3, 81, requires_grad=True)
    a, b = torch.randn_like(pred), torch.randn_like(pred)

    def gradients(direction):
        return {
            name: ([torch.autograd.grad(t, pred, retain_graph=True)[0] for t in terms], mass)
            for name, terms, mass in loss.losses(pred, a, b, direction=direction)
        }

    selected, combined = gradients(mode), gradients("both")
    assert list(selected) == loss.objectives(mode) and len(selected) == count
    assert loss.objectives(mode, core=True) == [mode + "_full", mode + "_student_16"]
    for name in selected:
        assert name.startswith(mode)
        torch.testing.assert_close(selected[name], combined[name], rtol=0, atol=0)


def test_student_filter():
    prefix = phase1.STUDENTS["pb-forward-42"][2]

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
    assert len(phase1.student_files(info, prefix, phase1.REVISION)) == 4
    info.sha = "main"
    with pytest.raises(ValueError):
        phase1.student_files(info, prefix, phase1.REVISION)


def test_pinned_root_and_nested_exports(tmp_path, monkeypatch):
    names = ["smopd-forward-42", "smopd-reverse-43", "pb-forward-42", "pb-reverse-43"]
    calls = []
    sha = "a" * 40
    repo, pinned, folder = phase1.STUDENTS["smopd-forward-42"]
    assert pinned == "42d8b8af9b13886cd828db03287ce7561973ac9c"
    monkeypatch.setitem(phase1.STUDENTS, "smopd-forward-42", (repo, None, folder))
    files = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]

    def model_info(repo, revision, files_metadata):
        assert files_metadata
        calls.append((repo, revision))
        folders = [phase1.STUDENTS[n][2] + "/" for n in names[-2:]] if repo == phase1.HUB else [""]
        return SimpleNamespace(
            sha=sha if revision == "main" else revision,
            siblings=[
                SimpleNamespace(rfilename=folder + name, size=20, lfs=SimpleNamespace(sha256="b" * 64))
                for folder in folders
                for name in [*files, "other/model.safetensors", "optimizer.pt"]
            ],
        )

    api = SimpleNamespace(model_info=model_info)
    specs = phase1.resolve_students(api, names, {})
    assert len(calls) == 3 and calls[0][1] == "main"
    assert specs["smopd-forward-42"]["revision"] == sha
    assert all(set(spec["files"]) == set(files) for spec in specs.values())
    assert phase1.resolve_students(api, names, specs) == specs
    assert calls[3][1] == sha
    info = model_info("test", sha, True)
    info.siblings[3].rfilename = "model-00001-of-00002.safetensors"
    with pytest.raises(ValueError, match="Missing student weights"):
        phase1.student_files(info, "", sha)

    def download(repo, *, revision, allow_patterns, token, **kw):
        assert repo == specs["smopd-forward-42"]["repo"] and revision == sha
        assert token == "test-token" and set(allow_patterns) == set(files)
        raise RuntimeError("download reached")

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    with pytest.raises(RuntimeError, match="download reached"):
        phase1.download_student(tmp_path, tmp_path, specs["smopd-forward-42"], "test-token")


@pytest.mark.parametrize("world", [1, 2])
def test_scheduling_resume(tmp_path, monkeypatch, world):
    jobs = phase1.tasks(tmp_path, "pb-forward-42", "hash")
    seen = []

    def spawn(worker, args, nprocs, join):
        assert nprocs == args[0] == world
        for i in range(nprocs):
            for p, t in args[1][i::nprocs]:
                stats.save_report(p, t, [dict(v=1)] * (22 * 7 * 6))
                seen.append(phase1.group_seed(t, 0))
        return SimpleNamespace(join=lambda timeout: True, processes=[])

    monkeypatch.setattr(torch.multiprocessing, "spawn", spawn)
    for _ in range(2):
        phase1.execute(jobs, {}, [], 1, world, stats.read_report)
    assert len(seen) == len(set(seen)) == 8
    with pytest.raises(ValueError):
        stats.read_report(jobs[0][0], dict(jobs[0][1], batch=7))


@pytest.mark.parametrize(("name", "n"), [("base", 11), ("pb-forward-42", 7), ("smopd-reverse-42", 4)])
def test_real_qwen_group_and_reporting(tmp_path, name, n):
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
    jobs = phase1.tasks(tmp_path, name, "test", True)[:1]
    path, identity = jobs[0]
    if name != "base":
        identity["direction"] = phase1.direction(name)
    phase1.process_batch(student, [a, b], tokenizer, "cpu", params, blocks, [[], []], path, identity, 2)
    rows = stats.read_report(path, identity)
    assert len(rows) == 3 * n * 5 * 6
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
        assert len(result.getnames()) == 8
        assert all("partial" not in item for item in result.getnames())


def test_study_size_and_recovery(tmp_path):
    rng = np.random.default_rng(18)
    g = rng.normal(size=(256, 7, 3, 8))
    masses = np.ones((256, 7, 2))
    lengths = np.ones(256, dtype=int)
    stats_rows = list(
        stats.analyze(g, masses, lengths, dict(early=2, middle=2, late=2, final=2), 123, direction="forward")
    )
    assert len(stats_rows) == 924
    path, task = phase1.tasks(tmp_path, "pb-forward-42", "test")[0]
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
    with pytest.raises(ValueError):
        phase1.recover(run, tmp_path, {path.name: dict(task, design="wrong")})
    assert not path.exists()
    phase1.recover(run, tmp_path, {path.name: task})
    assert stats.read_report(path, task) == stats_rows
    other, task2 = phase1.tasks(tmp_path, "smopd-forward-42", "test")[0]
    stats.save_report(other, task2, stats_rows)
    stats.consolidate(tmp_path, [(path, task), (other, task2)])
    assert json.loads((tmp_path / "completed.json").read_text()) == {
        "reports": 2,
        "summary_rows": 1512,
        "experiment_rows": {"a": 432, "b": 252},
    }
    with (tmp_path / "experiment_a.csv").open() as a, (tmp_path / "experiment_b.csv").open() as b:
        rows_a, rows_b = list(csv.DictReader(a)), list(csv.DictReader(b))
    assert {x["student"] for x in rows_b} == {"pb-forward-42", "smopd-forward-42"}
    assert {x["objective"] for x in rows_a} == set(loss.objectives("forward", core=True))
    assert {x["route"] for x in rows_b} == {"prompt"}
    assert [x for x in rows_a if x["route"] == "prompt"] == [
        x for x in rows_b if x["objective"] in loss.objectives("forward", core=True)
    ]
    with (tmp_path / "pb_vs_smopd.csv").open() as f:
        pairs = list(csv.DictReader(f))
    assert len(pairs) == 14
    assert {x["checkpoint"] for x in pairs} == {"smopd-forward-42", "pb-forward-42"}
    for x in pairs:
        assert float(x["pb_minus_smopd_mse"]) == pytest.approx(
            float(x["pb_mse_to_full"]) - float(x["smopd_mse_to_full"])
        )
        assert float(x["pb_mse_to_matched_smopd"]) == pytest.approx(float(x["pb_variance"]) + float(x["pb_bias_sq"]))
        if x["objective"] == "forward_full":
            assert float(x["smopd_mse_to_full"]) == 0
