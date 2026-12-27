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

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir

from cmopd import run
from cmopd.publish import training_env, upload_teacher


def make_export(out):
    export = out / "global_step_150" / "actor" / "huggingface"
    export.mkdir(parents=True)
    for name in ["config.json", "tokenizer.json", "tokenizer_config.json", "optimizer.pt", ".env"]:
        (export / name).write_text("{}")
    (export / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"lm_head": "model-00001-of-00001.safetensors"}})
    )
    (export / "model-00001-of-00001.safetensors").write_bytes(b"mock weights")
    return export


class Hub:
    def __init__(self, private=True):
        self.private = private
        self.uploads = []
        self.sizes = {}

    def create_repo(self, *, repo_id, repo_type, private, exist_ok):
        assert repo_type == "model" and private and exist_ok

    def model_info(self, repo_id, revision=None, files_metadata=False):
        if files_metadata:
            assert revision == "commit"
        files = [SimpleNamespace(rfilename=name, size=size) for name, size in self.sizes.items()]
        return SimpleNamespace(private=self.private, siblings=files)

    def upload_folder(self, *, repo_id, folder_path, allow_patterns, **kwargs):
        from pathlib import Path

        assert set(allow_patterns) == {
            "model-00001-of-00001.safetensors",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "model.safetensors.index.json",
        }
        self.sizes = {name: (Path(folder_path) / name).stat().st_size for name in allow_patterns}
        self.uploads.append(repo_id)
        return SimpleNamespace(oid="commit")


def test_tracking_config_and_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_PROJECT", "my-project")
    monkeypatch.setenv("WANDB_API_KEY", "tracking-secret")
    monkeypatch.setenv("HF_TOKEN", "upload-secret")
    args = run.parse_args(["--wandb", "--upload-teachers", "--seed", "7"])
    opts = run.overrides(run.RUNS[0], args)
    assert "tracking-secret" not in str(opts) and "upload-secret" not in str(opts)
    with initialize_config_dir(config_dir=str(run.ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_trainer", overrides=opts)
    assert cfg.trainer.project_name == "my-project"
    assert list(cfg.trainer.logger) == ["console", "file", "wandb"]
    env = training_env(run.ROOT, tmp_path, args)
    assert env["WANDB_API_KEY"] == "tracking-secret" and "HF_TOKEN" not in env
    assert env["WANDB_RUN_GROUP"] == "study-seed-7"
    assert env["WANDB_RESUME"] == "allow"
    assert env["WANDB_RUN_ID"] == training_env(run.ROOT, tmp_path, args)["WANDB_RUN_ID"]
    second = tmp_path / "other"
    second.mkdir()
    assert env["WANDB_RUN_ID"] != training_env(run.ROOT, second, args)["WANDB_RUN_ID"]


def test_only_completed_private_specialists(tmp_path):
    export = make_export(tmp_path)
    with pytest.raises(ValueError):
        upload_teacher(Hub(), "test", run.RUNS[0], 42, export, tmp_path)
    (tmp_path / "completed").touch()
    with pytest.raises(ValueError):
        upload_teacher(Hub(), "test", run.RUNS[2], 42, export, tmp_path)
    hub = Hub(private=False)
    with pytest.raises(RuntimeError, match="non-private"):
        upload_teacher(hub, "test", run.RUNS[0], 42, export, tmp_path)
    assert not hub.uploads
    for flag in ("--upload-only", "--upload-teachers"):
        with pytest.raises(SystemExit):
            run.parse_args(["--smoke", flag])


def test_after_training_and_retry_without_gpus(tmp_path, monkeypatch):
    hub = Hub()
    monkeypatch.setattr(run, "hub_client", lambda: (hub, "test"))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(run, "prepare", lambda _: None)
    common = ["--output", str(tmp_path), "--seed", "7"]
    args = run.parse_args(common)
    trained = []

    def simulate(command, **kwargs):
        name = json.loads(next(arg.split("=", 1)[1] for arg in command if arg.startswith("trainer.experiment_name=")))
        if name == "teacher_format_gdpo":
            assert hub.uploads == ["test/c-mopd-teacher-accuracy-seed-7"]
        trained.append(name)
        make_export(args.root / name)

    monkeypatch.setattr(run.subprocess, "run", simulate)
    run.main([*common, "--execute", "--upload-teachers"])
    assert len(trained) == 13
    assert hub.uploads == ["test/c-mopd-teacher-accuracy-seed-7", "test/c-mopd-teacher-format-seed-7"]
    receipt = args.root / "teacher_format_gdpo" / "hf_upload.json"
    assert json.loads(receipt.read_text())["revision"] == "commit"
    receipt.unlink()
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    run.main([*common, "--upload-only"])
    assert hub.uploads[2:] == ["test/c-mopd-teacher-format-seed-7"]
    assert len(trained) == 13


def test_missing_remote_files_fail_verification(tmp_path, monkeypatch):
    export = make_export(tmp_path)
    (tmp_path / "completed").touch()
    hub = Hub()
    monkeypatch.setattr(hub, "upload_folder", lambda **kwargs: SimpleNamespace(oid="incomplete"))
    monkeypatch.setattr(hub, "model_info", lambda *args, **kwargs: SimpleNamespace(private=True, siblings=[]))
    with pytest.raises(RuntimeError, match="verify"):
        upload_teacher(hub, "test", run.RUNS[1], 42, export, tmp_path)
    assert not (tmp_path / "hf_upload.json").exists()


def test_fixed_teacher_repeats(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(run, "prepare", lambda _: None)
    monkeypatch.setattr(run, "hub_client", lambda: pytest.fail("Teacher reuse must not publish"))
    monkeypatch.setenv("WANDB_API_KEY", "mock")
    teachers = run.parse_args(["--output", str(tmp_path)]).root
    common = ["--output", str(tmp_path), "--teacher-seed", "42", "--execute", "--wandb"]
    launched = []

    def simulate(command, **kwargs):
        opts = {k: json.loads(v) for k, v in (a.split("=", 1) for a in command[3:])}
        name = opts["trainer.experiment_name"]
        seed = opts["data.seed"]
        assert opts["actor_rollout_ref.rollout.seed"] == seed
        assert opts["actor_rollout_ref.actor.data_loader_seed"] == seed
        assert kwargs["env"]["WANDB_RUN_GROUP"] == f"study-seed-{seed}"
        assert name not in {r.name for r in run.RUNS[:2]}
        if run.EXPERIMENTS[name].schedule:
            prefix = "+actor_rollout_ref.actor.cmopd."
            assert opts[prefix + "seed"] == seed
            for key, teacher in zip(["accuracy_path", "format_path"], run.RUNS[:2], strict=True):
                assert opts[prefix + key] == str(run.export_path(teachers, teacher.name, 150))
        out = teachers.parent / f"seed_{seed}" / name
        assert opts["trainer.default_local_dir"] == str(out)
        make_export(out)
        launched.append((seed, name))

    monkeypatch.setattr(run.subprocess, "run", simulate)
    make_export(teachers / run.RUNS[0].name)
    with pytest.raises(FileNotFoundError):
        run.main([*common, "--seed", "43"])
    assert not launched
    make_export(teachers / run.RUNS[1].name)
    for seed in (43, 44, 43):
        run.main([*common, "--seed", str(seed)])
    assert launched == [(seed, r.name) for seed in (43, 44) for r in run.RUNS[2:]]
    assert not list(teachers.glob("*/completed"))
    for flags in (["--upload-only"], ["--upload-teachers"], ["--only", run.RUNS[0].name]):
        with pytest.raises(SystemExit):
            run.parse_args(["--teacher-seed", "42", *flags])


@pytest.mark.parametrize(("flag", "variants"), [("--fusion", run.FUSION_RUNS), ("--full-step", run.FULL_STEP_RUNS)])
def test_extension_reuses_original_teachers(tmp_path, monkeypatch, flag, variants):
    base = ["--output", str(tmp_path), "--teacher-seed", "42", "--execute"]
    teachers = run.parse_args(base).root
    for teacher in run.RUNS[:2]:
        make_export(teachers / teacher.name)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(run, "prepare", lambda _: None)
    launched = []

    def simulate(command, **kwargs):
        opts = {k: json.loads(v) for k, v in (a.split("=", 1) for a in command[3:])}
        prefix = "+actor_rollout_ref.actor.cmopd."
        name = opts[prefix + "experiment"]
        assert opts[prefix + "accuracy_path"] == str(run.export_path(teachers, run.RUNS[0].name, 150))
        assert opts[prefix + "format_path"] == str(run.export_path(teachers, run.RUNS[1].name, 150))
        if flag == "--full-step":
            assert run.EXPERIMENTS[name].k is None and not run.EXPERIMENTS[name].reverse
            assert run.EXPERIMENTS[name].schedule in ("random_step", "alternating_step")
        else:
            assert run.EXPERIMENTS[name].schedule == "smopd"
        launched.append((opts["data.seed"], name))
        make_export(Path(opts["trainer.default_local_dir"]))

    monkeypatch.setattr(run.subprocess, "run", simulate)
    for seed in (42, 43, 42):
        run.main([*base, flag, "--seed", str(seed)])
    assert launched == [(seed, r.name) for seed in (42, 43) for r in variants]
    run.main([*base, "--only", variants[-1].name, "--seed", "44"])
    assert launched[-1] == (44, variants[-1].name)
