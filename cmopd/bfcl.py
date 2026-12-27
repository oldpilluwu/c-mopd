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
from types import SimpleNamespace

CATEGORIES = ("simple_python", "multiple", "parallel", "parallel_multiple")
INSTRUCTION = """You are a tool-use assistant. Select the appropriate function calls for the user.
Use the exact function names and parameter types. Return one JSON object per line in one tool_call block.
Use this format:
<think>brief reasoning</think>
<tool_call>
{"name":"function_name","parameters":{"parameter_name":"value"}}
</tool_call>

Available functions:
"""


def records():
    import bfcl_eval

    data = Path(bfcl_eval.__file__).parent / "data"
    for category in CATEGORIES:
        filename = f"BFCL_v4_{category}.json"
        truth = {
            r["id"]: r["ground_truth"]
            for r in map(json.loads, (data / "possible_answer" / filename).read_text().splitlines())
        }
        for row in map(json.loads, (data / filename).read_text().splitlines()):
            yield row["id"], (category, row, truth.pop(row["id"]))
        if truth:
            raise ValueError("Unmatched BFCL answer IDs")


def calls(text):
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


def score(text, record):
    from bfcl_eval.constants.enums import Language
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
    from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker

    MODEL_CONFIG_MAPPING.setdefault("cmopd", SimpleNamespace(underscore_to_dot=False))
    category, row, answer = record
    try:
        prediction = calls(text)
    except (ValueError, RecursionError):
        return dict(ast=False, invalid=True, reason="invalid_call")
    try:
        verdict = ast_checker(
            deepcopy(row["function"]), prediction, deepcopy(answer), Language.PYTHON, category, "cmopd"
        )
    except (TypeError, ValueError, KeyError, IndexError, AttributeError, OverflowError, RecursionError) as exc:
        return dict(ast=False, invalid=True, reason=f"checker_{type(exc).__name__}")
    valid = bool(verdict["valid"])
    return dict(ast=valid, invalid=False, reason=None if valid else verdict.get("error_type", "wrong_call"))


def main():
    examples = dict(records())
    if len(examples) != 1000:
        raise ValueError("Unexpected BFCL v4 subset")
    if sys.argv[1] == "prompts":
        for key, (category, row, _) in examples.items():
            system = dict(role="system", content=INSTRUCTION + json.dumps(row["function"], ensure_ascii=False))
            print(json.dumps(dict(id=key, category=category, messages=[system, *row["question"][0]])))
    elif sys.argv[1] == "score":
        with Path(sys.argv[2]).open() as f:
            for line in f:
                row = json.loads(line)
                print(json.dumps([score(text, examples[row["id"]]) for text in row["answers"]]))
    else:
        raise SystemExit("Use prompts or score PREDICTIONS")


if __name__ == "__main__":
    main()
