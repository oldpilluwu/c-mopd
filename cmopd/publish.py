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

"""Experiment tracking and publication of completed, local specialist exports."""

import json
import os
import re
from pathlib import Path
from uuid import uuid4

from .experiments import RUNS

# Only model assets from the final HF export may leave the training directory.
MODEL_FILES = {
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "merges.txt",
    "vocab.json",
}


def training_env(root: Path, out: Path, args) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
    # Qwen is public. The Hub write credential belongs to the launcher alone.
    env.pop("HF_TOKEN", None)
    env.pop("HUGGING_FACE_HUB_TOKEN", None)
    if args.wandb:
        run_id = out / "wandb_run_id"
        if not run_id.exists():
            run_id.write_text(uuid4().hex)
        env.update(
            WANDB_RUN_ID=run_id.read_text().strip(),
            WANDB_RESUME="allow",
            WANDB_RUN_GROUP=getattr(args, "group", None) or f"{'smoke' if args.smoke else 'study'}-seed-{args.seed}",
            WANDB_DIR=str(out),
        )
    else:
        env.pop("WANDB_API_KEY", None)
    return env


def hub_client():
    from huggingface_hub import HfApi

    token = os.getenv("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN on the pod to a Hugging Face write token.")
    api = HfApi(token=token)
    account = api.whoami()
    if (account.get("auth") or {}).get("accessToken", {}).get("role") == "read":
        raise SystemExit("HF_TOKEN needs permission to create and write private model repositories.")
    return api, account["name"]


def upload_teacher(api, owner, run, seed, export, out):
    if run not in RUNS[:2] or not (out / "completed").is_file():
        raise ValueError("Only completed specialist teachers can be uploaded")
    role = "accuracy" if run == RUNS[0] else "format"
    repo_id = f"{owner}/c-mopd-teacher-{role}-seed-{seed}"
    upload_export(api, repo_id, run, seed, export, out)


def upload_export(api, repo_id, run, seed, export, out):
    """Upload only the model files of a completed run to a private repository."""
    if not (out / "completed").is_file():
        raise ValueError("Only completed exports can be uploaded")
    receipt = out / "hf_upload.json"
    if receipt.exists():
        prior = json.loads(receipt.read_text())
        if prior["repo_id"] != repo_id:
            raise RuntimeError("The recorded upload targets a different Hugging Face repository")
        print(f"Already uploaded {repo_id} at {prior['revision']}", flush=True)
        return

    index = export / "model.safetensors.index.json"
    if index.exists():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        if not shards or any(not re.fullmatch(r"model-[0-9]+-of-[0-9]+\.safetensors", s) for s in shards):
            raise ValueError(f"Unexpected model shard names in {export}")
    else:
        shards = {"model.safetensors"}
    names = shards | {name for name in MODEL_FILES if (export / name).is_file()}
    if not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= names:
        raise ValueError(f"Missing model or tokenizer files in {export}")
    for name in names:
        path = export / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Invalid export file {path}")

    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    info = api.model_info(repo_id)
    if info.private is not True:
        raise RuntimeError(f"Refusing to upload to non-private repository {repo_id}")
    commit = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(export),
        allow_patterns=sorted(names),
        commit_message=f"Export {run.name} from c-mopd, seed {seed}",
    )
    remote = api.model_info(repo_id, revision=commit.oid, files_metadata=True)
    sizes = {item.rfilename: item.size for item in remote.siblings}
    if any(sizes.get(name) != (export / name).stat().st_size for name in names):
        raise RuntimeError(f"Could not verify the remote export for {repo_id}")
    receipt.write_text(json.dumps({"repo_id": repo_id, "revision": commit.oid}, indent=2))
    print(f"Verified https://huggingface.co/{repo_id}/tree/{commit.oid}", flush=True)
