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

"""Decode tool calls as data. Never execute model-generated text."""

import json
import math
import re


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite number")
    return number


_DECODER = json.JSONDecoder(object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite)


def _objects(text):
    """A JSON array or one or more newline-separated objects, possibly pretty printed."""
    text = text.strip()
    items = []
    while text:
        item, end = _DECODER.raw_decode(text)
        items.append(item)
        rest = text[end:]
        if rest.strip() and not re.match(r"^[ \t]*[\n\r]", rest):
            raise ValueError("Unexpected content after tool call")
        text = rest.lstrip()
    if len(items) == 1 and isinstance(items[0], list):
        items = items[0]
    if not items:
        raise ValueError("No calls")
    for call in items:
        if (
            not isinstance(call, dict)
            or set(call) != {"name", "parameters"}
            or not isinstance(call["name"], str)
            or not call["name"].strip()
            or not isinstance(call["parameters"], dict)
        ):
            raise ValueError("Expected name and parameters")
    return items


def parse_calls(text):
    """Allow the RLLA envelope, bare JSON, or an array. Reject partial parses."""
    body = text.strip()
    if body.startswith("<think>"):
        _, end, body = body.partition("</think>")
        if not end:
            raise ValueError("Unclosed think block")
        body = body.strip()
    if not body.startswith("<tool_call>"):
        return _objects(body)

    result = []
    while body.startswith("<tool_call>"):
        block, end, body = body.removeprefix("<tool_call>").partition("</tool_call>")
        if not end:
            raise ValueError("Unclosed tool call")
        result.extend(_objects(block))
        body = body.strip()
    if body and not re.fullmatch(r"<response>(?:(?!</?tool_call>|</?response>).)*</response>", body, re.S):
        raise ValueError("Unexpected text outside tool call")
    return result
