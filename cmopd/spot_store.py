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

"""Authenticated, incremental public Hub commits for one PB study."""

import hashlib
import hmac
import json
import os
import tempfile
import time
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from huggingface_hub import CommitOperationAdd

INDEX = "pb-index.json"
NAME = "c-mopd-pb-recovery-v1"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def retry(call):
    for attempt in range(4):
        try:
            return call()
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if attempt == 3 or (status and status < 500 and status not in (408, 429)):
                raise
            print(f"Retrying Hub request after {type(exc).__name__}", flush=True)
            time.sleep(5 * 2**attempt)


def keys(password, salt):
    if len(password) < 16:
        raise ValueError("Use a separate strong PB_BACKUP_PASSWORD of at least 16 characters")
    material = hashlib.scrypt(password.encode(), salt=salt, n=2**16, r=8, p=1, dklen=64, maxmem=128 * 1024**2)
    return material[:32], AESGCM(material[32:])


class Store:
    """Each record publishes its files and authenticated index in the same conditional commit."""

    def __init__(self, api, repo, directory, password, *, read_only=False):
        self.api, self.repo, self.directory = api, repo, directory
        if not read_only:
            retry(lambda: api.create_repo(repo, private=False, exist_ok=True))
        info = retry(lambda: api.repo_info(repo))
        if info.private or info.id != repo or not info.sha:
            raise RuntimeError(f"Expected public model repository {repo} with a main branch")
        self.head = info.sha
        names = {f.rfilename for f in info.siblings}
        if INDEX in names:
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                index = json.loads(self.download(INDEX, tmp).read_bytes())
            sig = index.pop("signature")
            self.key, self.cipher = keys(password, bytes.fromhex(index["salt"]))
            if not hmac.compare_digest(sig, self.sign(index)) or index["repo"] != repo:
                raise RuntimeError(f"Incorrect backup password or invalid index in {repo}")
            if index["version"] != 1:
                raise RuntimeError("Recovery repository does not match this study")
            self.index = index
        else:
            if read_only or names - {".gitattributes"}:
                raise RuntimeError(f"Refusing to adopt unrelated repository {repo}")
            salt = os.urandom(16)
            self.key, self.cipher = keys(password, salt)
            self.index = dict(version=1, repo=repo, salt=salt.hex(), records={})
            purpose = "Final student models and measurements"
            card = (
                f"# PB-MOPD\n\n{purpose} for Qwen2.5 1.5B and 3B, seeds 42 and 43. "
                "See [the experiment design](https://github.com/oldpilluwu/c-mopd/blob/master/cmopd/PB.md). "
                "Raw token data and per-example files are encrypted. "
                "Use the huggingface subdirectories for inference.\n"
            )
            self.commit("Initialize PB study", self.index, [("README.md", card.encode())])
        print(f"Public backup https://huggingface.co/{repo} at {self.head}", flush=True)

    def sign(self, index):
        return hmac.digest(self.key, encode(index), "sha256").hex()

    def download(self, name, tmp):
        return Path(retry(lambda: self.api.hf_hub_download(self.repo, name, revision=self.head, local_dir=tmp)))

    def commit(self, message, index, files):
        payload = encode(dict(index, signature=self.sign(index)))

        def push():
            ops = [CommitOperationAdd(name, src) for name, src in [*files, (INDEX, payload)]]
            return self.api.create_commit(self.repo, operations=ops, commit_message=message, parent_commit=self.head)

        result = retry(push)
        self.head = result.oid
        self.index = index
        print(f"Hub committed {message} ({self.head})", flush=True)

    def verify(self, tag=None):
        """Verify the committed export with Hub metadata before releasing local checkpoints."""
        info = retry(lambda: self.api.repo_info(self.repo, files_metadata=True))
        if info.sha != self.head:
            raise RuntimeError(f"Concurrent changes in {self.repo}")
        files = {f.rfilename: f for f in info.siblings}
        records = self.index["records"]
        entries = records[tag].values() if tag else (e for r in records.values() for e in r.values())
        for entry in entries:
            name = entry["remote"]
            f = files[name]
            if f.size != entry["size"] or (f.lfs and f.lfs.sha256 != entry["sha256"]):
                raise RuntimeError(f"Hub verification failed for {name}")

    def __contains__(self, tag):
        return tag in self.index["records"]

    def path(self, name):
        path = self.directory / name
        if path.resolve() != path or not path.is_relative_to(self.directory) or Path(name).is_absolute():
            raise ValueError(f"Unsafe backup path {name}")
        return path

    def save(self, tag, public=(), protected=()):
        records = self.index["records"]
        entries, uploads = {}, []
        with tempfile.TemporaryDirectory(dir=self.directory) as tmp:
            for sealed, paths in ((False, public), (True, protected)):
                for path in paths:
                    name = path.relative_to(self.directory).as_posix()
                    if self.path(name) != path or not path.is_file() or not path.stat().st_size:
                        raise ValueError(f"Missing backup file {path}")
                    remote = name
                    if sealed:
                        remote += ".enc.bin"
                        nonce = os.urandom(12)
                        ciphertext = self.cipher.encrypt(nonce, path.read_bytes(), name.encode())
                        path = Path(tmp) / str(len(entries))
                        path.write_bytes(nonce + ciphertext)
                    entries[name] = dict(remote=remote, sha256=digest(path), size=path.stat().st_size)
                    uploads.append((remote, path))
            if not entries:
                raise ValueError(f"Empty backup {tag}")
            index = dict(self.index, records={**records, tag: entries})
            self.commit(tag, index, uploads)

    def fetch(self, tag, *, reports_only=False, skip_models=False):
        """Restore only what is needed for paired comparisons when a student is complete."""
        with tempfile.TemporaryDirectory(dir=self.directory) as tmp:
            for name, entry in self.index["records"][tag].items():
                if skip_models and "/actor/huggingface/" in name:
                    continue
                if reports_only and Path(name).name not in {
                    "report.json",
                    "comparison.json",
                    "scores.json",
                    "metrics.json",
                }:
                    continue
                target = self.path(name)
                if target.is_file() and entry["remote"] == name and digest(target) == entry["sha256"]:
                    continue
                src = self.download(entry["remote"], tmp)
                if digest(src) != entry["sha256"]:
                    raise ValueError(f"Corrupt Hub file {name}")
                if entry["remote"] != name:
                    data = src.read_bytes()
                    src.write_bytes(self.cipher.decrypt(data[:12], data[12:], name.encode()))
                target.parent.mkdir(parents=True, exist_ok=True)
                src.replace(target)


def main():
    """Recover analysis files without requiring a GPU or a Hub write token."""
    import argparse
    import getpass

    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", action="store_true", help="Also download the final students")
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    password = os.getenv("PB_BACKUP_PASSWORD") or getpass.getpass("Backup password: ")
    store = Store(HfApi(token=False), f"oldpilluwu/{NAME}", directory, password, read_only=True)
    for tag in store.index["records"]:
        store.fetch(tag, skip_models=not args.models)
    print(f"Recovered analysis files in {directory}")


if __name__ == "__main__":
    main()
