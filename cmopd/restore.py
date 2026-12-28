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

"""Read-only Hub restoration for the two-teacher study."""

import hashlib
import json
import os
from pathlib import Path

from .experiments import TWO_TEACHER_RUNS
from .publish import MODEL_FILES
from .run import verify_export

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
ROLES = ("base", "accuracy", "format")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def student_repo(owner, name):
    return f"{owner}/c-mopd-student-{name.replace('_', '-')}-seed-42"


def resolve(api, manifest, students=False, *, base_only=None, sources=None):
    """Resolve mutable tags just once. A resumed study must keep the same model IDs."""
    pinned = json.loads(manifest.read_text()) if manifest.exists() else {}
    owner = os.getenv("CMOPD_HF_OWNER", "oldpilluwu")
    models = {}
    roles = (*ROLES, *(r.name for r in TWO_TEACHER_RUNS)) if students else ROLES
    if base_only:
        if students:
            raise ValueError("Cannot restore students for a base-only download")
        roles = ("base",)
    if sources:
        if students or base_only or tuple(sources) != ROLES:
            raise ValueError("Explicit sources must specify base, accuracy and format in order")
    for role in roles:
        old = pinned.get(role, {})
        repo = os.getenv(f"CMOPD_{role.upper()}_REPO") or old.get("repo")
        if role == "base":
            repo = base_only or BASE
        elif not repo:
            repo = f"{owner}/c-mopd-teacher-{role}-seed-42" if role in ROLES else student_repo(owner, role)
        revision_key = "CMOPD_3B_BASE_REVISION" if base_only else f"CMOPD_{role.upper()}_REVISION"
        revision = os.getenv(revision_key) or old.get("revision", "main")
        if sources:
            repo, ref = sources[role]
            revision = ref or old.get("revision", "main")
        info = api.model_info(repo, revision=revision, files_metadata=True)
        if not info.sha or (old and (info.sha != old["revision"] or repo != old["repo"])):
            raise ValueError(f"Changed {role} source. Use a new study directory.")
        files = {}
        for f in info.siblings:
            name = f.rfilename
            if name not in MODEL_FILES and not (Path(name).name == name and name.endswith(".safetensors")):
                continue
            if not f.size:
                raise ValueError(f"Missing file metadata for {repo}/{name}")
            files[name] = {"bytes": f.size, "sha256": f.lfs.sha256 if f.lfs else None}
        if not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= files.keys():
            raise ValueError(f"Incomplete tokenizer or config in {repo}")
        models[role] = {"repo": repo, "revision": info.sha, "files": files}
    if len({m["repo"] for m in models.values()}) != len(roles):
        raise ValueError("Use distinct model repositories")
    if pinned and pinned != models:
        raise ValueError("Model manifest mismatch. Use a new study directory.")
    write_json(manifest, models)
    return models


def check_model(path, spec):
    for name, meta in spec["files"].items():
        file = path / name
        if file.stat().st_size != meta["bytes"]:
            raise ValueError(f"Unexpected file size for {file}")
        if meta["sha256"]:
            with file.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != meta["sha256"]:
                    raise ValueError(f"Corrupt checkpoint file {file}")
    verify_export(path)
    return json.loads((path / "config.json").read_text())


def restore(directory, students=False, *, base_only=None, sources=None):
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer

    token = os.getenv("HF_TOKEN") or (None if base_only else True)  # also allow an existing hf auth login
    manifest = directory / "sources.json"
    models = resolve(HfApi(token=token), manifest, students=students, base_only=base_only, sources=sources)
    paths = {}
    for role, spec in models.items():
        path = directory / role
        print(f"Restoring {role} from {spec['repo']} at {spec['revision']}", flush=True)
        snapshot_download(
            repo_id=spec["repo"],
            revision=spec["revision"],
            token=token,
            allow_patterns=list(spec["files"]),
            local_dir=path,
        )
        cfg = check_model(path, spec)
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        shape = tuple(cfg[k] for k in ("model_type", "vocab_size", "hidden_size", "num_hidden_layers"))
        if role == "base":
            expected, vocabulary = shape, tok.get_vocab()
        elif shape != expected or tok.get_vocab() != vocabulary:
            raise ValueError(f"{role} and base model must share architecture and token IDs")
        paths[role] = path
    return paths
