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

EXPERIMENTS = {run.name: run for run in RUNS}
ACCURACY, FORMAT, BOTH = 0, 1, 2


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
