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

"""Check benchmark coverage and print proposed GDPO teacher weights. No model training."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

from .run import prepare

MANYIF = (
    "https://raw.githubusercontent.com/kenoharada/Multiple-Instructions-Following/"
    "5c1ba29e631e2bbee981ebd620898c2750c5ddbf/data/manyifeval.jsonl"
)
DIGEST = "a51085f0a75d648d36ef5f8d59f7f4f02aa8358977f7e976e588f65d233feab6"
TOOL_SKILLS = ("format", "tool_names", "argument_keys", "argument_values")
# Each tuple is one check with possibly several mutually exclusive rule IDs.
IF_SKILLS = {
    "required_words": [("keywords:frequency", "keywords:existence")],
    "forbidden_words": [("keywords:forbidden_words",)],
    "letter_count": [("keywords:letter_frequency",)],
    "comma_ban": [("punctuation:no_comma",)],
    "length": [
        (
            "length_constraints:number_words",
            "length_constraints:number_sentences",
            "length_constraints:number_paragraphs",
        )
    ],
    "case": [("change_case:capital_word_frequency", "change_case:english_lowercase", "change_case:english_capital")],
    "title_and_quotes": [("detectable_format:title",), ("startend:quotation",)],
    "bullets_and_placeholders": [
        ("detectable_format:number_bullet_lists",),
        ("detectable_content:number_placeholders",),
    ],
}


def profiles(skills, count):
    """Split 80% of the mass over a teacher's block and 20% over all objectives."""
    skills = tuple(skills)
    if count not in (2, 4, 8) or len(skills) % count or not skills or len(set(skills)) != len(skills):
        raise ValueError("Need distinct skills split evenly between 2, 4 or 8 specialists")
    width = len(skills) // count
    result = []
    for start in range(0, len(skills), width):
        focus = skills[start : start + width]
        weights = {skill: 0.2 / len(skills) + (0.8 / width if skill in focus else 0) for skill in skills}
        result.append({"focus": focus, "weights": weights})
    return result


def instruction_coverage(records):
    strata = Counter()
    tasks = set()
    covered = Counter()
    for row in records:
        ids = row["instruction_id_list"]
        strata[len(ids)] += 1
        if len(ids) != 10:
            continue
        if row["task_prompt"] in tasks:
            raise ValueError("Duplicate ten-rule base prompt")
        tasks.add(row["task_prompt"])
        for skill, checks in IF_SKILLS.items():
            if any(sum(i in variants for i in ids) != 1 for variants in checks):
                raise ValueError(f"Missing or ambiguous {skill} in prompt {row['key']}")
            covered[skill] += 1
    if not tasks:
        raise ValueError("Ten-rule split is empty")
    return {"rows_by_rule_count": dict(sorted(strata.items())), "ten_rule_tasks": len(tasks), "coverage": dict(covered)}


def tool_coverage(answers):
    counts = Counter()
    for answer in answers:
        counts["rows"] += 1
        if "<tool_call>" not in answer:
            counts["no_call"] += 1
            continue
        body = answer.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip()
        calls = [json.loads(line) for line in body.splitlines()]
        names = [c["name"] for c in calls]
        counts["with_calls"] += bool(calls)
        counts["with_arguments"] += any(c["parameters"] for c in calls)
        counts["multiple_calls"] += len(calls) > 1
        counts["repeated_tool"] += len(set(names)) < len(names)
    return dict(counts)


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolrl", type=Path, default=Path("data/rlla_4k"))
    parser.add_argument("--manyifeval", type=Path, default=Path("data/manyifeval.jsonl"))
    args = parser.parse_args()
    prepare(args.toolrl)
    path = args.manyifeval
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(MANYIF, timeout=90) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError(f"Unexpected ManyIFEval data at {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    tool = {}
    for split in ("train", "test"):
        rows = pq.read_table(args.toolrl / f"{split}.parquet", columns=["reward_model"])["reward_model"]
        tool[split] = tool_coverage(r.as_py()["ground_truth"] for r in rows)
    instructions = instruction_coverage(json.loads(line) for line in raw.splitlines())
    tool["profiles"] = {n: profiles(TOOL_SKILLS, n) for n in (2, 4)}
    instructions["profiles"] = {n: profiles(IF_SKILLS, n) for n in (2, 4, 8)}
    print(json.dumps({"toolrl": tool, "manyifeval": instructions}, indent=2))


if __name__ == "__main__":
    main()
