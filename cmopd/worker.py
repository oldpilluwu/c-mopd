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
        if actor.loss_agg_mode != "token-mean" or actor.ulysses_sequence_parallel_size != 1:
            raise ValueError("Colocated OPD requires token-mean aggregation and sequence parallelism 1")
        if actor.use_fused_kernels or actor.pad_to_length:
            raise ValueError("Colocated OPD requires raw packed logits, no fused kernels or length buckets")
        self.teachers = LocalTeachers.load(
            [params["accuracy_path"], params["format_path"]], self.experiment, params["chunk_size"], device
        )

    def assign_teachers(self, data, update: int, rank: int, world_size: int):
        # Tag each row before dynamic microbatch packing, not inside the microbatch.
        size = data.shape[0]
        choices = assignment(self.experiment.schedule, size * world_size, update, self.seed)
        data["cmopd_route"] = torch.tensor(choices[rank * size : (rank + 1) * size], dtype=torch.long)

    def __call__(self, model_output, data, dp_group=None):
        from verl.utils.logger.metric import Metric

        logits = model_output.pop("cmopd_logits")
        anchor, metrics = self.anchor(model_output=model_output, data=data, dp_group=dp_group)
        routes = data["cmopd_route"]
        total = self.teachers.loss_sum(logits, data["input_ids"], data["response_mask"], routes)
        # verl sums microbatch losses; FSDP averages over ranks.
        kl = total * data["dp_size"] / max(1, data["batch_num_tokens"])
        metrics["actor/cmopd_kl"] = Metric("sum", kl.detach())
        for name, other in (("accuracy", FORMAT), ("format", ACCURACY)):
            count = (routes != other).sum() * data["dp_size"]
            metrics[f"actor/{name}_teacher_rows"] = Metric("sum", count)
        return anchor + self.coefficient * kl, metrics
