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

"""ToolRL API-Bank. One reference call per item, with exact name and argument matching."""

import hashlib
import json
from urllib.request import urlopen

from .calls import parse_calls

REVISION = "8cee13ec0ca72f0461da372a93a6fd8140dbb840"
SOURCE = f"https://raw.githubusercontent.com/qiancheng0/ToolRL/{REVISION}/benchmarks/API-Bank"
LEVELS = {
    "L1": (399, "51ebc8209ba467ce4cc1854d23b2cfd89759f3c45ff2aaf90de4f003162ea98f"),
    "L2": (67, "75c8097b3127d1f7aec13edb6b7a8428565d753b107f2b1e20daa3d0cfda51db"),
    "L3": (131, "57228427976f05725d9cf2f0ab03ac16487efaed67d5a929b28e974b9b27ef05"),
}


def tasks(directory, smoke=False):
    directory.mkdir(parents=True, exist_ok=True)
    result = []
    for level, (count, digest) in LEVELS.items():
        file = directory / f"level-{level[1:]}-api_processed.json"
        if file.exists():
            raw = file.read_bytes()
        else:
            with urlopen(f"{SOURCE}/{file.name}", timeout=120) as response:
                raw = response.read()
        raw = raw.replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected API-Bank data at {file}")
        if not file.exists():
            temp = file.with_suffix(".tmp")
            temp.write_bytes(raw)
            temp.replace(file)
        rows = json.loads(raw)
        if len(rows) != count:
            raise ValueError(f"Unexpected item count in {file}")
        for index, row in enumerate(rows[:1] if smoke else rows):
            truth = row["answer"]
            if isinstance(truth, list):
                (truth,) = truth
            messages = [dict(role=role, content=row[role]) for role in ("system", "user")]
            result.append(dict(id=f"{level}-{index}", category=level, messages=messages, truth=truth))
    return result


def score(text, truth):
    try:
        calls = parse_calls(text)
    except (ValueError, RecursionError):
        calls = []
    # The TRL experiment accepts any complete matching call. Also quantify overprediction.
    name = any(c["name"] == truth["name"] for c in calls)
    exact = any(c["name"] == truth["name"] and c["parameters"] == truth["parameters"] for c in calls)
    reason = None
    if not calls:
        reason = "invalid_call"
    elif not name:
        reason = "wrong_tool"
    elif not exact:
        reason = "wrong_arguments"
    return dict(
        exact=exact,
        single_exact=exact and len(calls) == 1,
        correct_tool=name,
        multiple_calls=len(calls) > 1,
        invalid=not calls,
        reason=reason,
    )
