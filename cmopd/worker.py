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

"""FSDP actor loss adapter. No teacher Ray workers or dedicated GPUs."""

import torch

from .distill import LocalTeachers
from .experiments import ACCURACY, EXPERIMENTS, FORMAT, assignment


class ColocatedLoss:
    def __init__(self, actor, anchor, device):
        params = actor.cmopd
        self.anchor = anchor
        self.experiment = EXPERIMENTS[params["experiment"]]
        self.seed = params["seed"]
        self.coefficient = params["coefficient"]
        self.replay_dir = params.get("replay_dir")
        self.instrument = params.get("instrument", False)
        if actor.loss_agg_mode != "token-mean" or actor.ulysses_sequence_parallel_size != 1:
            raise ValueError("Colocated OPD requires token-mean aggregation and sequence parallelism 1")
        if actor.use_fused_kernels or actor.pad_to_length:
            raise ValueError("Colocated OPD requires raw packed logits, no fused kernels or length buckets")
        self.teachers = LocalTeachers.load(
            [params["accuracy_path"], params["format_path"]], self.experiment, params["chunk_size"], device
        )

        self.teacher_profile = None
        if params.get("profile_dir"):
            from .teacher_profile import TeacherProfile

            self.teacher_profile = TeacherProfile(params["profile_dir"], self.teachers.models)
            self.teachers.profile = self.teacher_profile

    def assign_teachers(self, data, update: int, rank: int, world_size: int):
        # Tag each row before dynamic microbatch packing, not inside the microbatch.
        self.update = update
        if getattr(self, "teacher_profile", None) is not None:
            self.teacher_profile.start(update, rank)
        size = data.shape[0]
        if self.experiment.schedule == "prompt_balanced":
            if "cmopd_prompt" not in data:
                raise ValueError("PB-MOPD requires prompt assignments from the synchronous v1 trainer")
            tags = data["cmopd_prompt"]
            if tags.is_nested:
                tags = torch.stack(tags.unbind())
            if tags.shape != (size, 2):
                raise ValueError("Expected one prompt number and route per rollout")
            data["cmopd_route"] = tags[:, 1].contiguous()
            return
        choices = assignment(self.experiment.schedule, size * world_size, update, self.seed)
        data["cmopd_route"] = torch.tensor(choices[rank * size : (rank + 1) * size], dtype=torch.long)

    def __call__(self, model_output, data, dp_group=None):
        from verl.utils.logger.metric import Metric

        logits = model_output.pop("cmopd_logits")
        anchor, metrics = self.anchor(model_output=model_output, data=data, dp_group=dp_group)
        routes = data["cmopd_route"]
        stats = {}
        timed = self.instrument and logits.is_cuda and self.teacher_profile is None
        if timed:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
        total = self.teachers.loss_sum(logits, data["input_ids"], data["response_mask"], routes, stats)
        if timed:
            end.record()
            end.synchronize()
            metrics["actor/cmopd_forward_ms"] = Metric("sum", start.elapsed_time(end))
        if self.instrument:
            lengths = torch.stack([m.sum() for m in data["response_mask"].unbind()]).to(routes.device)
        for key, value in stats.items():
            metrics[f"actor/cmopd_{key}"] = Metric("sum", value * data["dp_size"] / max(1, data["batch_num_tokens"]))
        # verl sums microbatch losses; FSDP averages over ranks.
        kl = total * data["dp_size"] / max(1, data["batch_num_tokens"])
        metrics["actor/cmopd_kl"] = Metric("sum", kl.detach())
        for name, other in (("accuracy", FORMAT), ("format", ACCURACY)):
            count = (routes != other).sum() * data["dp_size"]
            metrics[f"actor/{name}_teacher_rows"] = Metric("sum", count)
            if self.instrument:
                tokens = lengths[routes != other].sum() * data["dp_size"]
                metrics[f"actor/{name}_teacher_tokens"] = Metric("sum", tokens)
        return anchor + self.coefficient * kl, metrics
