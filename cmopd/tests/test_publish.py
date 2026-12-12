import json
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
