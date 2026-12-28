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

"""Standalone BFCL v4 adapter. Run in the separate bfcl-eval environment."""

import json
import re
import sys
from copy import deepcopy
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from .calls import parse_calls
from .toolrl_prompt import format_prompt

CATEGORIES = ("simple_python", "multiple", "parallel", "parallel_multiple")
SIMPLE = ("simple_python", "simple_java", "simple_javascript")
OTHER = CATEGORIES[1:]
LIVE = ("live_simple", "live_multiple", "live_parallel", "live_parallel_multiple")
COUNTS = dict(zip((*SIMPLE, *OTHER, *LIVE), (400, 100, 50, 200, 200, 200, 258, 1053, 16, 24), strict=True))
INSTRUCTION = """You are a tool-use assistant. Select the appropriate function calls for the user.
Use the exact function names and parameter types. Return one JSON object per line in one tool_call block.
Use this format:
<think>brief reasoning</think>
<tool_call>
{"name":"function_name","parameters":{"parameter_name":"value"}}
</tool_call>

Available functions:
"""


def records(full=False):
    import bfcl_eval

    data = Path(bfcl_eval.__file__).parent / "data"
    for category in COUNTS if full else CATEGORIES:
        filename = f"BFCL_v4_{category}.json"
        truth = {
            r["id"]: r["ground_truth"]
            for r in map(json.loads, (data / "possible_answer" / filename).read_text().splitlines())
        }
        if len(truth) != COUNTS[category]:
            raise ValueError(f"Unexpected BFCL count for {category}")
        for row in map(json.loads, (data / filename).read_text().splitlines()):
            yield row["id"], (category, row, truth.pop(row["id"]))
        if truth:
            raise ValueError("Unmatched BFCL answer IDs")


def calls(text):
    return [{c["name"]: c["parameters"]} for c in parse_calls(text)]


def tagged_calls(text):
    """Preserve the original parser as a separate formatting diagnostic."""
    blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S)
    if len(blocks) != 1 or text.count("<tool_call>") != 1 or text.count("</tool_call>") != 1:
        raise ValueError("Expected one tool_call block")
    result = []
    for line in blocks[0].strip().splitlines():
        obj = json.loads(line)
        if (
            not isinstance(obj, dict)
            or set(obj) != {"name", "parameters"}
            or not isinstance(obj["name"], str)
            or not isinstance(obj["parameters"], dict)
        ):
            raise ValueError("Expected name and parameters")
        result.append({obj["name"]: obj["parameters"]})
    if not result:
        raise ValueError("No calls")
    return result


def _grade(prediction, record):
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    MODEL_CONFIG_MAPPING.setdefault("cmopd", SimpleNamespace(underscore_to_dot=False))
    category, row, answer = record
    language = {"simple_java": Language.JAVA, "simple_javascript": Language.JAVASCRIPT}.get(category, Language.PYTHON)
    try:
        verdict = ast_checker(deepcopy(row["function"]), prediction, deepcopy(answer), language, category, "cmopd")
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError, RecursionError) as exc:
        return dict(ast=False, invalid=True, reason=f"checker_{type(exc).__name__}")
    valid = bool(verdict["valid"])
    return dict(ast=valid, invalid=False, reason=None if valid else verdict.get("error_type", "wrong_call"))


def score(text, record):
    try:
        tagged = tagged_calls(text)
    except (ValueError, RecursionError):
        tagged = None
    try:
        prediction = calls(text)
    except (ValueError, RecursionError):
        prediction = None
    result = _grade(prediction, record) if prediction else dict(ast=False, invalid=True, reason="invalid_call")
    original = result if tagged == prediction else _grade(tagged, record) if tagged else None
    result["tagged_ast"] = bool(original and original["ast"])
    result["tagged_invalid"] = not original or original["invalid"]
    return result


def category_weight(category):
    """Contribution of a category mean to the combined BFCL AST score."""
    if category in LIVE:
        return 0.5 * COUNTS[category] / sum(COUNTS[c] for c in LIVE)
    if category in SIMPLE:
        return 0.5 / (4 * len(SIMPLE))
    if category in OTHER:
        return 0.5 / 4
    raise ValueError(f"Unknown BFCL category {category}")


def aggregate(metrics):
    """BFCL AST summary following the category weighting in the TRL experiment."""
    for stat in ("greedy", "avg@8", "pass@8"):
        scores = {cat: metrics[f"bfcl-v4/{cat}/ast/{stat}"] for cat in COUNTS}
        nonlive = 2 * sum(category_weight(c) * scores[c] for c in (*SIMPLE, *OTHER))
        live = 2 * sum(category_weight(c) * scores[c] for c in LIVE)
        for name, value in (("non_live", nonlive), ("live", live), ("combined", mean([nonlive, live]))):
            metrics[f"bfcl-v4/{name}/ast/{stat}"] = value


def prompt(row, full):
    if full:
        from bfcl_eval.utils import add_language_specific_hint_to_function_doc

        functions = add_language_specific_hint_to_function_doc([deepcopy(row)])[0]["function"]
        (turns,) = row["question"]
        return format_prompt(turns, functions)
    system = dict(role="system", content=INSTRUCTION + json.dumps(row["function"], ensure_ascii=False))
    return [system, *row["question"][0]]


def main():
    full = "--full" in sys.argv
    examples = dict(records(full))
    if sys.argv[1] == "prompts":
        for key, (category, row, _) in examples.items():
            print(json.dumps(dict(id=key, category=category, messages=prompt(row, full))))
    elif sys.argv[1] == "score":
        with Path(sys.argv[2]).open() as f:
            for line in f:
                row = json.loads(line)
                record = examples[row["id"]]
                if record[0] != row["category"]:
                    raise ValueError(f"BFCL category mismatch for {row['id']}")
                print(json.dumps([score(text, record) for text in row["answers"]]))
    else:
        raise SystemExit("Use prompts or score PREDICTIONS [--full]")


if __name__ == "__main__":
    main()
