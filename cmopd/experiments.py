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

"""Single source of truth for the sequential study and distributed teacher assignments."""

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Experiment:
    name: str
    weights: tuple[float, float] = (0.5, 0.5)  # accuracy, format
    schedule: str | None = None
    reverse: bool = False
    k: int | None = 16
    logit_fusion: bool = False
    combined_topk: bool = False  # Select after combining the full vocabulary.
    renormalize_both: bool = False
    student_topk: bool = False


RUNS = [
    Experiment("teacher_accuracy_gdpo", (0.9, 0.1)),
    Experiment("teacher_format_gdpo", (0.1, 0.9)),
    Experiment("baseline_balanced_gdpo"),
]
for reverse in (False, True):
    for schedule in ("smopd", "rollout_balanced", "random_step", "alternating_step"):
        prefix = f"{schedule}_{'reverse' if reverse else 'forward'}_kl"
        RUNS.append(Experiment(prefix + "_top16", schedule=schedule, reverse=reverse))
        if not reverse and schedule in ("smopd", "rollout_balanced"):
            RUNS.append(Experiment(prefix + "_full_vocab", schedule=schedule, k=None))

# Keep the original study and seed repeats unchanged. Fusion runs are opt-in.
FUSION_RUNS = (
    Experiment("smopd_forward_kl_top16_combined", schedule="smopd", combined_topk=True),
    Experiment("smopd_logit_fusion_forward_kl_top16_combined", schedule="smopd", logit_fusion=True, combined_topk=True),
    Experiment("smopd_logit_fusion_forward_kl_top16_pooled", schedule="smopd", logit_fusion=True),
    Experiment("smopd_logit_fusion_reverse_kl_top16", schedule="smopd", reverse=True, logit_fusion=True),
)
FULL_STEP_RUNS = tuple(
    Experiment(f"{schedule}_forward_kl_full_vocab", schedule=schedule, k=None)
    for schedule in ("random_step", "alternating_step")
)
MATCHED_RUNS = tuple(
    Experiment(
        f"smopd_{direction}_kl_top16_combined_renorm",
        schedule="smopd",
        reverse=direction == "reverse",
        combined_topk=True,
        renormalize_both=True,
    )
    for direction in ("forward", "reverse")
)
PROMPT_RUNS = (
    Experiment("prompt_balanced_forward_kl_full_vocab", schedule="prompt_balanced", k=None),
    Experiment("prompt_balanced_reverse_kl_top16", schedule="prompt_balanced", reverse=True, logit_fusion=True),
)
TOP32_RUNS = tuple(
    Experiment(f"{schedule}_forward_kl_student_top32", schedule=schedule, k=32, student_topk=True)
    for schedule in ("smopd", "prompt_balanced")
)
EXPERIMENTS = {
    run.name: run for run in (*RUNS, *FUSION_RUNS, *FULL_STEP_RUNS, *MATCHED_RUNS, *PROMPT_RUNS, *TOP32_RUNS)
}
TWO_TEACHER_RUNS = (
    RUNS[2],
    EXPERIMENTS["smopd_forward_kl_full_vocab"],
    EXPERIMENTS["rollout_balanced_forward_kl_full_vocab"],
    *MATCHED_RUNS,
)
# Both reverse losses select the student's tokens before restricting the target.
# Keep these distinct from MATCHED_RUNS, which rank the mixed teacher probabilities.
STUDENT_REVERSE_RUNS = (
    EXPERIMENTS["smopd_reverse_kl_top16"],
    EXPERIMENTS["rollout_balanced_reverse_kl_top16"],
)
LOGIT_REVERSE = EXPERIMENTS["smopd_logit_fusion_reverse_kl_top16"]
ACCURACY, FORMAT, BOTH = 0, 1, 2


def prompt_assignment(uids, update: int, seed: int, responses: int = 8) -> list[tuple[int, int]]:
    """Return (prompt number, route) in trajectory order, before sharding or packing.

    Use UID equality only. The UUID values themselves change across identical runs.
    """
    if responses < 2 or responses % 2 or update < 0 or not len(uids):
        raise ValueError("Prompt balancing requires an even response count and a nonempty batch")
    groups: dict[str, list[int]] = {}
    for row, uid in enumerate(uids):
        if not isinstance(uid, str) or not uid:
            raise ValueError("Missing rollout prompt UID")
        groups.setdefault(uid, []).append(row)
    rng = Random(f"cmopd/prompt/{seed}/{update}")
    result = [(-1, -1)] * len(uids)
    for group, rows in enumerate(groups.values()):
        if len(rows) != responses:
            raise ValueError(f"Expected {responses} responses per prompt, got {len(rows)} for group {group}")
        rng.shuffle(rows)
        for index, row in enumerate(rows):
            result[row] = (group, ACCURACY if index < responses // 2 else FORMAT)
    return result


def assignment(schedule: str, size: int, update: int, seed: int) -> list[int]:
    """One global permutation per optimizer update, replayable after checkpoint resume."""
    if size <= 0 or update < 0:
        raise ValueError("Expected a nonempty batch and a zero-based update index")
    rng = Random(f"cmopd/{seed}/{update}")
    if schedule == "smopd":
        return [BOTH] * size
    if schedule == "rollout_balanced":
        if size % 2:
            raise ValueError("Exact balance requires an even global optimizer batch")
        choices = [ACCURACY, FORMAT] * (size // 2)
        rng.shuffle(choices)
        return choices
    if schedule == "random_step":
        return [rng.randrange(2)] * size
    if schedule == "alternating_step":
        return [update % 2] * size
    raise ValueError(f"Unknown schedule: {schedule}")
