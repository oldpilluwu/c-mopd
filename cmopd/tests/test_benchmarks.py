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
import json
from types import SimpleNamespace

import pytest

from cmopd import api_bank, benchmarks, bfcl, evaluate, judge
from cmopd.calls import parse_calls
from cmopd.restore import write_json

GOLD = {"name": "lookup", "parameters": {"id": "5"}}
CALL = json.dumps(GOLD)
TAGGED = f"<tool_call>{CALL}</tool_call>"
WRONG = '{"name":"lookup","parameters":{"id":5}}'


@pytest.mark.parametrize(
    "text",
    [CALL, TAGGED, f"<think>...</think>{TAGGED}<response>done</response>", f"[{CALL}]", json.dumps(GOLD, indent=2)],
)
def test_call_formats(text):
    assert parse_calls(text) == [GOLD]
    assert api_bank.score(text, GOLD)["single_exact"]
    assert bfcl.calls(text) == [{"lookup": {"id": "5"}}]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[]",
        f"<think>{CALL}</think>",
        f"{TAGGED} unfinished",
        f"{CALL}\nbad",
        '{"name":"lookup","name":"lookup","parameters":{}}',
        '{"parameters":{"id":"5"}}',
        '{"name":"lookup","parameters":[]}',
        '{"name":"lookup","parameters":{"id":NaN}}',
        '{"name":"lookup","parameters":{"id":1e999}}',
    ],
)
def test_invalid_call(text):
    assert api_bank.score(text, GOLD)["invalid"]
    with pytest.raises(ValueError):
        bfcl.calls(text)


def test_exact_arguments_and_count():
    for text in (f"{TAGGED}{TAGGED}", f"{WRONG}\n{CALL}", f"[{CALL},{WRONG}]"):
        result = api_bank.score(text, GOLD)
        assert result["exact"] and result["multiple_calls"] and not result["single_exact"]
        assert len(bfcl.calls(text)) == 2
    for args in ({}, {"id": "5", "other": 1}, {"id": 5}):
        assert api_bank.score(json.dumps(dict(name="lookup", parameters=args)), GOLD)["reason"] == "wrong_arguments"
    assert api_bank.score(CALL.replace("lookup", "delete"), GOLD)["reason"] == "wrong_tool"


def test_api_data_integrity(tmp_path, monkeypatch):
    raw = json.dumps([dict(system="s", user="u", answer=[GOLD]), dict(system="a", user="b", answer=GOLD)]).encode()
    file = tmp_path / "level-1-api_processed.json"
    file.write_bytes(raw)
    monkeypatch.setattr(api_bank, "LEVELS", {"L1": (2, hashlib.sha256(raw).hexdigest())})
    tasks = api_bank.tasks(tmp_path)
    assert tasks[0]["truth"] == tasks[1]["truth"] == GOLD
    assert api_bank.tasks(tmp_path, smoke=True) == tasks[:1]
    assert [m["content"] for m in tasks[0]["messages"]] == ["s", "u"]
    file.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="Unexpected API-Bank"):
        api_bank.tasks(tmp_path)


def test_bfcl_old_and_new(monkeypatch):
    def check(prediction, record):
        return dict(ast=prediction == [{"lookup": {"id": "5"}}], invalid=False, reason=None)

    monkeypatch.setattr(bfcl, "_grade", check)
    assert bfcl.score(TAGGED, None)["tagged_ast"]
    result = bfcl.score(CALL, None)
    assert result["ast"] and result["tagged_invalid"] and not result["tagged_ast"]
    assert not bfcl.score(WRONG, None)["ast"]
    assert bfcl.score("bad", None)["invalid"]


def test_bfcl_weighting():
    metrics = {
        f"bfcl-v4/{category}/ast/{stat}": float(category in {"simple_java", "live_multiple"})
        for category in bfcl.COUNTS
        for stat in ("greedy", "avg@8", "pass@8")
    }
    bfcl.aggregate(metrics)
    assert sum(bfcl.COUNTS.values()) == 2501
    assert metrics["bfcl-v4/non_live/ast/greedy"] == pytest.approx(1 / 12)
    assert metrics["bfcl-v4/live/ast/avg@8"] == pytest.approx(1053 / 1351)
    assert metrics["bfcl-v4/combined/ast/pass@8"] == pytest.approx((1 / 12 + 1053 / 1351) / 2)


def test_saved_evaluation_and_judge(tmp_path):
    folder = tmp_path / "eval/base/api-bank"
    tasks = [
        dict(id=f"L1-{i}", category="L1", truth=GOLD, messages=[dict(role="user", content="find")]) for i in range(2)
    ]
    write_json(folder / "tasks.json", tasks)
    raw = folder / "generations.jsonl"
    rows = [
        dict(id=t["id"], category="L1", answers=[answer, CALL, *([WRONG] * 7)])
        for t, answer in zip(tasks, [CALL, "<think>private</think>" + WRONG], strict=True)
    ]
    raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
    metrics = evaluate.score_rows(folder, "api-bank", tasks, raw)
    assert metrics["api-bank/all/exact/greedy"] == 0.5
    assert metrics["api-bank/all/exact/avg@8"] == 0.125
    assert metrics["api-bank/L1/exact/pass@8"] == 1.0
    benchmarks.summary(SimpleNamespace(root=tmp_path, wandb=False), ["base"], ["api-bank"])
    assert "api-bank/all/exact/greedy,0.5" in (tmp_path / "comparison.csv").read_text()
    judge.main([str(tmp_path)])
    assert not (tmp_path / "judged.csv").exists()
    with pytest.raises(ValueError, match="Malformed"):
        judge.review(folder, "qwen3.7-plus", lambda payload: '{"equivalent":"yes"}')
    sent = []

    def send(payload):
        sent.append(payload)
        return '{"equivalent":true,"reason":"Mock verdict."}'

    counts = judge.review(folder, "qwen3.7-plus", send)
    assert counts["all"] == dict(n=2, exact=1, accepted=1, pending=0)
    judge.main([str(tmp_path)])
    with (tmp_path / "judged.csv").open() as stream:
        assert list(csv.DictReader(stream))[-1]["judged_greedy"] == "1.0"
    assert len(sent) == 1 and "private" not in json.dumps(sent)
    assert judge.review(folder, "different")["all"]["pending"] == 1
    with pytest.raises(ValueError, match="prompt order"):
        evaluate.score_rows(folder, "api-bank", tasks[::-1], raw)


def test_rescore_protects_source(tmp_path):
    with pytest.raises(ValueError, match="separate"):
        benchmarks.rescore(tmp_path, tmp_path / "new")


def test_benchmark_launcher(tmp_path, monkeypatch):
    import os

    import torch

    monkeypatch.setenv("HF_TOKEN", "fake")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(api_bank, "tasks", lambda path: [])
    models = {"base": tmp_path / "models/base", "accuracy": tmp_path / "models/accuracy"}

    def restore(path, students):
        assert students and path == tmp_path / "models"
        return models

    def evaluate_models(args, paths, benches):
        assert paths == models and args.base == models["base"]
        assert args.gpus == 4 and args.smoke and not args.wandb
        assert args.root == tmp_path / "smoke/both"
        assert "HF_TOKEN" not in os.environ
        assert tuple(benches) == ("api-bank", "bfcl-v4")
        for name in paths:
            for bench in benches:
                folder = args.root / "eval" / name / bench
                write_json(
                    folder / "scores.json", [dict(id="x", category="one", benchmark=bench, scores=[dict(ok=True)] * 9)]
                )
                write_json(folder / "metrics.json", {f"{bench}/all/ok/greedy": 1.0})

    monkeypatch.setattr(benchmarks, "restore", restore)
    monkeypatch.setattr(benchmarks, "evaluate", evaluate_models)
    benchmarks.main(["run", "--output", str(tmp_path), "--smoke", "--no-wandb"])
    assert (tmp_path / "smoke/both/comparison.csv").read_text().splitlines() == [
        "metric,base,accuracy",
        "api-bank/all/ok/greedy,1.0,1.0",
        "bfcl-v4/all/ok/greedy,1.0,1.0",
    ]
