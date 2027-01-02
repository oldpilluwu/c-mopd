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

"""CPU tests with the actual verl config, GDPO estimator, anchor and metric classes."""

from functools import partial

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from tensordict import TensorDict
from transformers import Qwen2Config, Qwen2ForCausalLM

from cmopd.experiments import LOGIT_REVERSE, MATCHED_RUNS, PROMPT_RUNS, STUDENT_REVERSE_RUNS, TOP32_RUNS
from cmopd.run import ROOT, RUNS, export_path, overrides, parse_args
from cmopd.worker import ColocatedLoss
from verl import DataProto
from verl.trainer.ppo.trainer_utils import compute_advantage
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.utils.losses import ppo_loss


def test_specialist_and_anchor_advantages():
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        for run, sign in zip(RUNS[:3], [1, -1, 0], strict=True):
            cfg = compose(config_name="ppo_trainer", overrides=overrides(run, parse_args([])))
            data = DataProto(
                batch=TensorDict(
                    {"response_mask": torch.ones(4, 3), "token_level_rewards": torch.zeros(4, 3)}, batch_size=[4]
                ),
                non_tensor_batch={
                    "uid": np.array(["p"] * 4, dtype=object),
                    "accuracy_reward": np.array([3, -3, 3, -3]),
                    "format_reward": np.array([0, 1, 1, 0]),
                },
            )
            out = compute_advantage(data, adv_estimator="gdpo", config=cfg.algorithm)
            # The epsilon in per-reward normalization leaves a small residual for opposing signals.
            value = out.batch["advantages"][0, 0].item()
            assert value * sign > 0.5 if sign else abs(value) < 1e-5
            assert out.batch["advantages"][2, 0] > 0


@pytest.mark.parametrize(
    "experiment", [RUNS[3], *MATCHED_RUNS, *STUDENT_REVERSE_RUNS, LOGIT_REVERSE, *PROMPT_RUNS, *TOP32_RUNS]
)
def test_worker_backward(tmp_path, experiment):
    torch.set_num_threads(1)
    args = parse_args(["--output", str(tmp_path)])
    args.two_teacher = True
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=overrides(experiment, args))
        actor = omega_conf_to_dataclass(cfg.actor_rollout_ref.actor)
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    for run in RUNS[:2]:
        Qwen2ForCausalLM(config).save_pretrained(export_path(args.root, run.name, args.steps))
    worker = ColocatedLoss(actor, partial(ppo_loss, config=actor), "cpu")

    def nt(a, b):
        return torch.nested.nested_tensor([torch.tensor(a), torch.tensor(b)], layout=torch.jagged)

    data = TensorDict(
        {
            "input_ids": nt([1, 2, 3], [4, 5, 6, 7]),
            "prompts": nt([1, 2], [4, 5]),
            "responses": nt([3], [6, 7]),
            "response_mask": nt([1], [1, 1]),
            "advantages": nt([1.0], [-1.0, -1.0]),
            "old_log_probs": nt([-3.0], [-3.0, -3.0]),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=3, global_batch_size=2)
    if experiment.schedule == "prompt_balanced":
        assert actor.cmopd["prompt_balanced"]
        data["cmopd_prompt"] = torch.tensor([[0, 0], [0, 1]])
    worker.assign_teachers(data, update=0, rank=0, world_size=1)
    logits = torch.randn(7, 32, requires_grad=True)
    ids = data["input_ids"]
    scores = logits.log_softmax(-1).gather(1, ids.values().roll(-1)[:, None]).squeeze(-1)
    output = {"cmopd_logits": logits, "log_probs": torch.nested.nested_tensor_from_jagged(scores, ids.offsets())}
    loss, metrics = worker(output, data)
    routed = experiment.schedule in ("rollout_balanced", "prompt_balanced")
    assert metrics["actor/accuracy_teacher_rows"].aggregate() == (1 if routed else 2)
    assert metrics["actor/format_teacher_rows"].aggregate() == (1 if routed else 2)
    assert metrics["actor/cmopd_kl"].aggregate() > 0
    tokens = sum(metrics[f"actor/{role}_teacher_tokens"].aggregate() for role in ("accuracy", "format"))
    assert tokens == (3 if routed else 6)
    if experiment.renormalize_both:
        for role in ("student", "teacher"):
            assert 0 < metrics[f"actor/cmopd_{role}_mass"].aggregate() < 1
    loss.backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.norm() > 0
