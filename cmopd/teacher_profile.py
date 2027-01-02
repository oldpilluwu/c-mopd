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

"""Per-rank accounting for real teacher computation in the colocated actor."""

import json
from contextlib import contextmanager
from pathlib import Path

import torch


class TeacherProfile:
    def __init__(self, directory, models):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        # parameters() deduplicates Qwen's tied input embedding and output head.
        self.weight_bytes = sum(p.numel() * p.element_size() for model in models for p in model.parameters())

    def start(self, update, rank):
        self.events = []
        self.row = dict(
            step=update + 1,
            rank=rank,
            teacher_weight_bytes=self.weight_bytes,
            sequences=0,
            input_tokens=0,
            response_tokens=0,
            teacher_rows=0,
            teacher_tokens=0,
            padded_teacher_tokens=0,
            supervised_tokens=0,
            head_tokens=0,
            encoder_ms=0.0,
            head_ms=0.0,
            max_teacher_logits_bytes=0,
        )
        torch.cuda.reset_peak_memory_stats()

    @contextmanager
    def _timer(self, field):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        try:
            yield
        finally:
            end.record()
            self.events.append((field, start, end))

    def encoder(self, sequences, positions, selected):
        lengths = [len(seq) for seq in sequences]
        responses = sum(pos.numel() for pos in positions)
        n = len(selected)
        self.row["sequences"] += len(lengths)
        self.row["input_tokens"] += sum(lengths)
        self.row["response_tokens"] += responses
        self.row["teacher_rows"] += len(lengths) * n
        self.row["teacher_tokens"] += sum(lengths) * n
        self.row["padded_teacher_tokens"] += max(lengths) * len(lengths) * n
        self.row["supervised_tokens"] += responses * n
        return self._timer("encoder_ms")

    def head(self, states):
        # Includes any projection performed again by non-reentrant checkpointing.
        self.row["head_tokens"] += sum(len(h) for h in states)
        return self._timer("head_ms")

    def logits(self, targets):
        size = sum(t.numel() * t.element_size() for t in targets)
        self.row["max_teacher_logits_bytes"] = max(self.row["max_teacher_logits_bytes"], size)

    def finish(self, world_size):
        from verl.utils.logger.metric import Metric

        # One fence per update, never synchronize between individual teacher calls.
        torch.cuda.current_stream().synchronize()
        for field, start, end in self.events:
            self.row[field] += start.elapsed_time(end)
        self.row["actor_peak_bytes"] = torch.cuda.max_memory_allocated()
        self.row["actor_reserved_bytes"] = torch.cuda.max_memory_reserved()
        path = self.directory / f"rank_{self.row['rank']}.jsonl"
        with path.open("w" if self.row["step"] == 1 else "a") as stream:
            stream.write(json.dumps(self.row, allow_nan=False) + "\n")
        self.events.clear()
        # verl averages SUM metrics across DP ranks. Scale rank-local work to node totals.
        metrics = {
            f"teacher_profile/{key}": Metric("sum", self.row[key] * world_size)
            for key in ("encoder_ms", "head_ms", "teacher_tokens", "padded_teacher_tokens", "head_tokens")
        }
        metrics["teacher_profile/actor_peak_gib"] = Metric("max", self.row["actor_peak_bytes"] / 1024**3)
        return metrics
