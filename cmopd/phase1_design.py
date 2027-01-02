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

"""Matched KL settings shared by the CPU-only plan, GPU workers and report validation."""

KS = (16, 32, 64)


def direction(student):
    method, mode, _ = student.split("-")
    if method not in ("smopd", "pb") or mode not in ("forward", "reverse"):
        raise ValueError(f"Expected a paired distillation checkpoint, got {student}")
    return mode


def objectives(direction="both", *, core=False):
    if direction not in ("forward", "reverse", "both"):
        raise ValueError(f"Unknown KL direction: {direction}")
    modes = ("forward", "reverse") if direction == "both" else (direction,)
    names = [f"{mode}_full" for mode in modes]
    for k in (16,) if core else KS:
        names.extend(f"{mode}_student_{k}" for mode in modes)
        if not core and "forward" in modes:
            names.append(f"forward_teacher_{k}")
    return names
