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

"""Single-GPU generation and paired prompt-level evaluation for the two-teacher study."""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from statistics import mean

from . import api_bank
from .bfcl import aggregate
from .restore import write_json
from .rlla import compute_score
from .run import ROOT

BFCL_PYTHON = ROOT / ".venv-bfcl/bin/python"


def bfcl(*args):
    result = subprocess.run(
        [os.getenv("CMOPD_BFCL_PYTHON", str(BFCL_PYTHON)), "-m", "cmopd.bfcl", *args],
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    )
    return list(map(json.loads, result.stdout.splitlines()))


def prompts(data, benchmark, smoke):
    if benchmark == "api-bank":
        return api_bank.tasks(data / "api-bank", smoke)
    if benchmark in ("bfcl", "bfcl-v4"):
        tasks = bfcl("prompts", *(["--full"] if benchmark == "bfcl-v4" else []))
        return list({r["category"]: r for r in reversed(tasks)}.values()) if smoke else tasks
    if benchmark != "rlla":
        raise ValueError(f"Unknown benchmark {benchmark}")
    import pyarrow.parquet as pq

    tasks = []
    for i, row in enumerate(pq.read_table(data / "test.parquet").to_pylist()):
        answer = row["reward_model"]["ground_truth"]
        tasks.append(
            dict(
                id=f"rlla_{i}",
                category="call" if "<tool_call>" in answer else "no_call",
                messages=row["prompt"],
                truth=answer,
            )
        )
    if len(tasks) != 80 or sum(t["category"] == "call" for t in tasks) != 71:
        raise ValueError("Unexpected RLLA split")
    return [next(t for t in tasks if t["category"] == c) for c in ("call", "no_call")] if smoke else tasks


def score_rlla(answer, truth):
    scores = compute_score("rlla", answer, truth, {})
    fmt = scores["format_reward"] == 1
    scores["format"] = fmt
    if "<tool_call>" in truth:
        tool = scores["accuracy_reward"] == 3
        scores.update(tool=tool, joint=fmt and tool, reason=None if fmt and tool else "tool" if not tool else "format")
    else:
        abstain = bool(re.search(r"<response>\s*\S.*?</response>", answer, re.S)) and not re.search(
            r"</?tool_call", answer
        )
        scores.update(
            abstain=abstain, reason=None if abstain and fmt else "call_or_missing_response" if not abstain else "format"
        )
    return scores


def prompt_metrics(scores):
    if len(scores) != 9:
        raise ValueError("Require one greedy answer followed by eight sampled answers")
    metrics = {}
    for key, greedy in scores[0].items():
        if key == "reason":
            continue
        values = [s[key] for s in scores[1:]]
        metrics[f"{key}/greedy"] = float(greedy)
        if isinstance(greedy, bool) and not key.endswith("invalid"):
            metrics[f"{key}/pass@8"] = float(any(values))
            metrics[f"{key}/avg@8"] = mean(values)
        else:
            metrics[f"{key}/sample_mean"] = mean(values)
    return metrics


def collect(rows):
    groups = {}
    for row in rows:
        values = prompt_metrics(row["scores"])
        for key, value in values.items():
            categories = [row["category"]]
            if key.split("/")[0] not in {"abstain", "tool", "joint"}:
                categories.append("all")
            for label in categories:
                groups.setdefault(f"{row['benchmark']}/{label}/{key}", {})[row["id"]] = value
    return groups


def paired(first, second, repeats=2000):
    """First minus second. Each resampling unit includes all eight generations of the prompt."""
    import numpy as np

    rng = np.random.default_rng(42)
    results = {}
    if first.keys() != second.keys():
        raise ValueError("Metric mismatch")
    for name, values in sorted(first.items()):
        if values.keys() != second[name].keys():
            raise ValueError("Prompt mismatch")
        delta = np.array([v - second[name][k] for k, v in values.items()])
        draws = rng.choice(delta, size=(repeats, len(delta))).mean(axis=1)
        results[name] = dict(delta=float(delta.mean()), n=len(delta), ci95=np.quantile(draws, [0.025, 0.975]).tolist())
    return results


def generate(llm, tasks, limit):
    from vllm import SamplingParams

    tokenizer = llm.get_tokenizer()
    for start in range(0, len(tasks), 32):
        chunk = tasks[start : start + 32]
        prompts = []
        settings = []
        for offset, task in enumerate(chunk):
            text = tokenizer.apply_chat_template(task["messages"], tokenize=False, add_generation_prompt=True)
            ids = tokenizer.encode(text, add_special_tokens=False)
            prompts.extend([{"prompt_token_ids": ids} for _ in range(9)])
            settings.append(SamplingParams(temperature=0, max_tokens=limit))
            for i in range(8):
                settings.append(
                    SamplingParams(
                        temperature=1, top_p=1, top_k=-1, max_tokens=limit, seed=42 + 8 * (start + offset) + i
                    )
                )
        results = llm.generate(prompts, sampling_params=settings, use_tqdm=False)
        if len(results) != len(settings):
            raise RuntimeError("Missing generations")
        for i, task in enumerate(chunk):
            items = [r.outputs[0] for r in results[9 * i : 9 * i + 9]]
            yield dict(
                id=task["id"],
                category=task["category"],
                answers=[o.text for o in items],
                finish_reasons=[o.finish_reason for o in items],
                first_sample_seed=42 + 8 * (start + i),
            )


def evaluate(args, benchmark, llm):
    folder = args.out / benchmark
    folder.mkdir(parents=True, exist_ok=True)
    tasks = prompts(args.data, benchmark, args.smoke)
    task_file = folder / "tasks.json"
    if task_file.exists() and json.loads(task_file.read_text()) != tasks:
        raise ValueError(f"Prompt set changed in {folder}. Use a fresh output directory.")
    write_json(task_file, tasks)
    limit = 128 if args.smoke else 1024
    raw = folder / "generations.jsonl"
    start = time.monotonic()
    if not raw.exists():
        temp = raw.with_suffix(".tmp")
        with temp.open("w") as f:
            for row in generate(llm, tasks, limit):
                f.write(json.dumps(row) + "\n")
        write_json(
            folder / "decoding.json",
            dict(
                model=str(args.model),
                temperature=1,
                top_p=1,
                top_k=-1,
                greedy_temperature=0,
                max_tokens=limit,
                answer_order=["greedy", *range(1, 9)],
                generation_seconds=time.monotonic() - start,
            ),
        )
        temp.replace(raw)
    score_rows(folder, benchmark, tasks, raw)


def score_rows(folder, benchmark, tasks, raw):
    rows = list(map(json.loads, raw.read_text().splitlines()))
    if [r["id"] for r in rows] != [t["id"] for t in tasks]:
        raise ValueError("Inconsistent prompt order")
    for row, task in zip(rows, tasks, strict=True):
        if row["category"] != task["category"] or len(row["answers"]) != 9:
            raise ValueError(f"Invalid category or answer count for {row['id']}")
    if benchmark in ("bfcl", "bfcl-v4"):
        scores = bfcl("score", raw, *(["--full"] if benchmark == "bfcl-v4" else []))
    else:
        scorer = api_bank.score if benchmark == "api-bank" else score_rlla
        scores = [[scorer(a, t["truth"]) for a in r["answers"]] for r, t in zip(rows, tasks, strict=True)]
    for row, values in zip(rows, scores, strict=True):
        row.update(benchmark=benchmark, scores=values)
    groups = collect(rows)
    write_json(folder / "scores.json", rows)
    metrics = {k: mean(v.values()) for k, v in groups.items()}
    if benchmark == "bfcl-v4":
        aggregate(metrics)
    write_json(folder / "metrics.json", metrics)
    print(
        folder.parent.name,
        benchmark,
        {k: v for k, v in metrics.items() if "/all/" in k or "/combined/" in k},
        flush=True,
    )
    return metrics


def main():
    from vllm import LLM

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "tokenizer", "data", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("benchmarks", nargs="+", choices=("rlla", "bfcl", "bfcl-v4", "api-bank"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    llm = LLM(
        model=str(args.model),
        tokenizer=str(args.tokenizer),
        generation_config="vllm",
        dtype="bfloat16",
        seed=42,
        max_model_len=16384,
        gpu_memory_utilization=0.75,
        tensor_parallel_size=1,
    )
    for benchmark in args.benchmarks:
        evaluate(args, benchmark, llm)


if __name__ == "__main__":
    main()
