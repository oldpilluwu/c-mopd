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

"""One PB student at a time, with durable results and only final weights on the Hub."""

import json
import os
import shutil
import subprocess
import time
from uuid import uuid4

from . import benchmarks, extend, pb, scale, two
from .publish import MODEL_FILES
from .restore import write_json
from .run import export_path, overrides, train, verify_export
from .spot_store import NAME, Store, retry

STEPS = (50, 100, 150)


def tensors(folder):
    return [folder / f"rank_{rank}.pt" for rank in range(2)]


def probe(store, args, name, student):
    folder = args.root / "probes" / name
    two.probe(args, name, student, extend.STUDENTS)
    report = folder / "report.json"
    values = json.loads(report.read_text())
    for target in ("smopd_forward_kl_full_vocab", pb.LOGIT_REVERSE.name):
        if "prompt_balanced" not in values[target]:
            raise ValueError(f"Incomplete probe {report}")
    store.save(str(folder.relative_to(store.directory)), [report, folder / "timing.json"], tensors(folder))


def run_training(store, out, command, **kwargs):
    """Watch atomic comparison reports. The Ray process never needs the Hub credential."""
    pending = [out / "replay" / f"step_{s}" for s in (0, 50, 100)]
    with subprocess.Popen(command, **kwargs) as process:
        try:
            while True:
                status = process.poll()
                while pending and (pending[0] / "comparison.json").is_file():
                    folder = pending.pop(0)
                    report = folder / "comparison.json"
                    if "prompt_balanced" not in json.loads(report.read_text()):
                        raise ValueError(f"Incomplete replay {report}")
                    store.save(str(folder.relative_to(store.directory)), [report], tensors(folder))
                if status is not None:
                    if status:
                        raise subprocess.CalledProcessError(status, command)
                    if pending:
                        raise RuntimeError(f"Missing replay {pending[0]}")
                    return
                time.sleep(2)
        except BaseException:
            if process.poll() is None:
                process.terminate()
            raise


def export_files(folder):
    verify_export(folder)
    index = folder / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() else {"model.safetensors"}
    return [folder / f for f in sorted(shards | MODEL_FILES) if (folder / f).is_file()]


def train_and_probe(store, args, run, tag):
    out = args.root / run.name
    final = export_path(args.root, run.name, 150)
    # Incomplete attempts have no portable intermediate weights. Never mix their
    # reports, W&B IDs or completion markers into the replacement attempt.
    if out.exists():
        out.rename(out.with_name(f".interrupted-{run.name}-{uuid4().hex}"))
    for step in STEPS:
        folder = args.root / "probes" / f"{run.name}_{step}"
        if folder.exists():
            folder.rename(folder.with_name(f".interrupted-{uuid4().hex}"))

    def launch(command, **kwargs):
        run_training(store, out, command, **kwargs)

    train(run, args, overrides(run, args), final, out, launcher=launch)
    for step in (50, 100):
        probe(store, args, f"{run.name}_{step}", export_path(args.root, run.name, step))
    # This is the recovery boundary. Replays and both intermediate probes are durable.
    store.save(tag, export_files(final), [out / "overrides.json", out / "metrics.jsonl"])
    store.verify(tag)


def student(store, args, run):
    out = args.root / run.name
    key = str(out.relative_to(store.directory))
    tag = f"{key}/trained"
    done = f"{key}/complete"
    final = export_path(args.root, run.name, 150)
    evaluation = args.root / "eval" / run.name
    print(f"PB student {key}", flush=True)
    if tag not in store:
        train_and_probe(store, args, run, tag)
    else:
        for step in (0, 50, 100):
            store.fetch(f"{key}/replay/step_{step}", reports_only=True)
        for step in (50, 100):
            store.fetch(f"{key.rsplit('/', 1)[0]}/probes/{run.name}_{step}", reports_only=True)
        if done not in store:
            store.fetch(tag)
            verify_export(final)
        else:
            print(f"Skipping completed student {key}", flush=True)

    name = f"{run.name}_150"
    last = str((args.root / "probes" / name).relative_to(store.directory))
    if last in store:
        store.fetch(last, reports_only=True)
    else:
        probe(store, args, name, final)
    for bench in scale.BENCHES:
        directory = evaluation / bench
        label = str(directory.relative_to(store.directory))
        if label in store:
            store.fetch(label, reports_only=True)
            continue
        two.evaluate(args, {run.name: final}, [bench])
        store.save(
            label,
            [directory / "metrics.json"],
            [directory / f for f in ("tasks.json", "scores.json", "generations.jsonl", "decoding.json")],
        )

    if done in store:
        if args.wandb:
            (evaluation / "logged").touch()
        return
    benchmarks.summary(args, [run.name], scale.BENCHES)
    receipt = evaluation / "complete.json"
    write_json(receipt, dict(student=key, steps=150, benchmarks=list(scale.BENCHES), wandb=args.wandb))
    store.verify()
    store.save(done, [receipt])
    # Only ephemeral checkpoints created in the spot tree. Never touch teacher paths.
    for attempt in (out, *args.root.glob(f".interrupted-{run.name}-*")):
        if attempt.is_symlink():
            continue
        for step in STEPS:
            checkpoint = attempt / f"global_step_{step}"
            if checkpoint.is_dir() and not checkpoint.is_symlink():
                shutil.rmtree(checkpoint)


def study(directory, logging):
    import torch
    from huggingface_hub import HfApi

    if logging and not os.getenv("WANDB_API_KEY"):
        raise SystemExit("Set WANDB_API_KEY or pass --no-wandb")
    if torch.cuda.device_count() != 2:
        raise SystemExit("Select exactly two visible GPUs")
    os.environ.setdefault("NCCL_NVLS_ENABLE", "0")
    password = os.environ.pop("PB_BACKUP_PASSWORD")
    token = os.environ["HF_TOKEN"]
    if password in (token, os.getenv("WANDB_API_KEY")):
        raise ValueError("Choose an independent PB_BACKUP_PASSWORD")
    api = HfApi(token=token)
    account = retry(api.whoami)
    if account["name"] != "oldpilluwu" or ((account.get("auth") or {}).get("accessToken") or {}).get("role") == "read":
        raise SystemExit("Use an oldpilluwu Hugging Face write token")
    store = Store(api, f"{account['name']}/{NAME}", directory, password)
    if "complete" in store:
        store.verify()
        store.fetch("complete")
        print(f"All 8 students already complete. Recovered summary files in {directory}", flush=True)
        return
    plan = dict(
        sources=pb.SOURCES,
        jobs=[(s, seed, [r.name for r in runs]) for s, seed, runs in pb.JOBS],
        benchmarks=list(scale.BENCHES),
        wandb=logging,
        project=os.getenv("WANDB_PROJECT"),
        entity=os.getenv("WANDB_ENTITY"),
    )
    design = directory / "study.json"
    if "design" in store:
        store.fetch("design")
        if json.loads(design.read_text()) != json.loads(json.dumps(plan)):
            raise ValueError("Study design or W&B settings changed")
    else:
        write_json(design, plan)
        store.save("design", [design])

    teachers = {
        s: extend.restore_models(directory.parent, directory, s, False, refs=refs) for s, refs in pb.SOURCES.items()
    }
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    pb.prepare(directory / "data")
    pb.api_bank.tasks(directory / "data/api-bank")
    for i, (size, seed, runs) in enumerate(pb.JOBS, 1):
        args = extend.configure(directory, size, seed, 2, logging)
        args.group = f"pb-spot-{size}-study-seed-{seed}"
        args.teachers = teachers[size]
        base = str((args.root / "probes/base_0").relative_to(directory))
        if base in store:
            store.fetch(base, reports_only=True)
        else:
            probe(store, args, "base_0", args.base)
        for run in runs:
            student(store, args, run)
        names = [r.name for r in runs]
        benchmarks.summary(args, names, scale.BENCHES)
        pair = f"{size}/seed_{seed}/paired"
        if pair not in store:
            store.save(pair, [args.root / "comparison.csv", args.root / "paired.json"])
        pb.summarize(directory, pb.JOBS[:i])
    store.verify()
    store.save("complete", [directory / f"{name}.csv" for name in ("scores", "variance", "replays")])
    print(f"Completed all 8 PB-MOPD runs. https://huggingface.co/{store.repo}", flush=True)
