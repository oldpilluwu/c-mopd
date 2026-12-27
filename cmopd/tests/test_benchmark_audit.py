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

import pytest

from cmopd.benchmark_audit import IF_SKILLS, TOOL_SKILLS, instruction_coverage, profiles, tool_coverage


@pytest.mark.parametrize("skills", [TOOL_SKILLS, IF_SKILLS])
def test_nested_profiles_keep_uniform_average(skills):
    for count in (2, 4, 8):
        if count > len(skills):
            with pytest.raises(ValueError):
                profiles(skills, count)
            continue
        rows = profiles(skills, count)
        assert len(rows) == count
        assert tuple(s for row in rows for s in row["focus"]) == tuple(skills)
        for row in rows:
            assert sum(row["weights"].values()) == pytest.approx(1)
        for name in skills:
            assert sum(row["weights"][name] for row in rows) / count == pytest.approx(1 / len(skills))


def test_all_ten_rules_required_once():
    rules = [variants[-1] for checks in IF_SKILLS.values() for variants in checks]
    row = {"task_prompt": "test", "instruction_id_list": rules, "key": 1}
    result = instruction_coverage([row, {"instruction_id_list": rules[:8]}])
    assert result["coverage"] == dict.fromkeys(IF_SKILLS, 1)
    with pytest.raises(ValueError, match="Duplicate"):
        instruction_coverage([row, row])
    rules[0] = rules[1]
    with pytest.raises(ValueError, match="required_words"):
        instruction_coverage([row])


def test_tool_coverage_counts_prompts():
    tool = '{"name": "a", "parameters": {}}'
    calls = [tool, tool, '{"name": "b", "parameters": {"x": 3}}']
    rows = [
        "<response>hello</response>",
        f"<tool_call>{tool}</tool_call>",
        "<tool_call>" + "\n".join(calls) + "</tool_call>",
    ]
    assert tool_coverage(rows) == {
        "rows": 3,
        "with_calls": 2,
        "with_arguments": 1,
        "no_call": 1,
        "multiple_calls": 1,
        "repeated_tool": 1,
    }
