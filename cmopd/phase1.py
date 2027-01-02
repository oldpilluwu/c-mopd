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

"""Sequential frozen 3B study. One full replica per GPU, with independent batches and no trainer."""

import argparse
import hashlib
import json
import os
import random
import tarfile
import time
from pathlib import Path
from uuid import uuid4

from .experiments import PROMPT_RUNS
from .pb import SOURCES
from .publish import MODEL_FILES
from .restore import check_model, restore, write_json
from .run import HASHES, prepare

HUB = "oldpilluwu/c-mopd-pb-recovery-v1"
REVISION = "6faaf5c4095c3eee294b36f97c8f58d1cc3e2e4c"
STUDENTS = {
    "base": None,
    **{
        f"pb-{'reverse' if run.reverse else 'forward'}-{seed}": (
            f"3b/study/seed_{seed}/{run.name}/global_step_150/actor/huggingface"
        )
        for seed in (42, 43)
        for run in PROMPT_RUNS
    },
}
SEED = 20270102


def student_files(info, prefix):
    files = {}
    for f in info.siblings:
        if not f.rfilename.startswith(prefix + "/"):
            continue
        name = f.rfilename.removeprefix(prefix + "/")
        if name in MODEL_FILES or (Path(name).name == name and name.endswith(".safetensors")):
            files[name] = dict(bytes=f.size, sha256=f.lfs.sha256 if f.lfs else None)
    if info.sha != REVISION or not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= files.keys():
        raise ValueError(f"Missing pinned student export {prefix}")
    if not any(k.endswith(".safetensors") and v["sha256"] for k, v in files.items()):
        raise ValueError(f"Missing student weights in {prefix}")
    return files


def download_student(folder, base, prefix, info):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    files = student_files(info, prefix)
    snapshot_download(
        HUB,
        revision=REVISION,
        allow_patterns=[f"{prefix}/{k}" for k in files],
        local_dir=folder,
        token=False,
        max_workers=3,
    )
    path = folder / prefix
    config = check_model(path, dict(files=files))
    expected = json.loads((base / "config.json").read_text())

    def vocab(folder):
        return AutoTokenizer.from_pretrained(folder, local_files_only=True).get_vocab()

    if any(config[k] != expected[k] for k in ("model_type", "vocab_size", "hidden_size", "num_hidden_layers")) or (
        vocab(path) != vocab(base)
    ):
        raise ValueError("Incompatible student export")
    return path


def prompt_batches(messages, test):
    """Sample disjoint training prompts excluding test texts and the original first 32."""

    def key(msg):
        return json.dumps(msg, sort_keys=True, ensure_ascii=False)

    seen = {key(msg) for msg in [*messages[:32], *test]}
    indices = []
    for i, msg in enumerate(messages):
        if key(msg) not in seen:
            indices.append(i)
            seen.add(key(msg))
    selected = random.Random(SEED).sample(indices, 256)
    return [selected[i : i + 32] for i in range(0, 256, 32)]


def tasks(root, student, digest, smoke=False):
    return [
        (
            root / f"{student}-b{batch}-rep{rep}.json.gz",
            dict(design=digest, student=student, batch=batch, repeat=rep, smoke=smoke),
        )
        for batch in range(1 if smoke else 8)
        for rep in range(2)
    ]


def group_seed(task, index):
    return SEED + ((task["batch"] * 2 + task["repeat"]) * 32 + index) * 100


def process_batch(student, teachers, tokenizer, device, params, blocks, messages, path, identity, limit):
    import numpy as np
    import torch

    from .phase1_loss import generate, measure
    from .phase1_stats import analyze, save_report

    tag = path.name.split(".")[0]
    scratch = path.parent / "partial" / identity["design"] / tag
    scratch.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    chunks = []
    for i, msg in enumerate(messages):
        file = scratch / f"{i}.pt"
        seed = group_seed(identity, i)
        if not file.exists():
            gradients, masses, lengths = [], [], []
            for ids, length in generate(student, tokenizer, msg, device, seed, limit):
                grad, mass = measure(student, teachers, params, ids, length)
                gradients.append(grad)
                masses.append(mass)
                lengths.append(length)
            g, m = torch.stack(gradients), torch.stack(masses)
            if len(lengths) != 8 or not torch.isfinite(g).all() or not torch.isfinite(m).all():
                raise ValueError(f"Bad gradient group {tag}/{i}")
            tmp = file.with_suffix(".tmp")
            torch.save((g, m, lengths), tmp)
            tmp.replace(file)
        chunks.append(torch.load(file, weights_only=True, map_location="cpu"))
        print(f"{device} {tag} prompt {i + 1}/{len(messages)} ({time.monotonic() - start:.0f}s)", flush=True)
    gradients, masses, lengths = zip(*chunks, strict=True)
    rows = list(
        analyze(
            torch.cat(gradients).numpy(),
            torch.cat(masses).numpy(),
            np.asarray(lengths).flatten(),
            blocks,
            group_seed(identity, 0),
        )
    )
    metadata = dict(
        device=torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else str(device),
        blocks=blocks,
        lengths=list(lengths),
        limit=limit,
    )
    save_report(path, identity, rows, metadata)
    for i in range(len(messages)):
        (scratch / f"{i}.pt").unlink()
    print(f"Saved {path} ({len(rows)} rows)", flush=True)


def worker(rank, world, jobs, paths, batches, limit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .distill import LocalTeachers
    from .phase1_loss import parameters

    os.environ.pop("WANDB_API_KEY", None)
    torch.set_num_threads(2)
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    tokenizer = AutoTokenizer.from_pretrained(paths["base"], local_files_only=True)
    student = (
        AutoModelForCausalLM.from_pretrained(
            paths["student"], dtype=torch.float32, attn_implementation="sdpa", local_files_only=True
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    teachers = LocalTeachers.load([paths["accuracy"], paths["format"]], PROMPT_RUNS[0], 256, device).models
    params, blocks = parameters(student)
    for path, task in jobs[rank::world]:
        process_batch(student, teachers, tokenizer, device, params, blocks, batches[task["batch"]], path, task, limit)


def execute(jobs, paths, batches, limit, gpus, on_finished):
    """Independent jobs avoid NCCL waits during uneven sequence generation."""
    import torch.multiprocessing as mp

    pending = [job for job in jobs if not job[0].exists()]
    if not pending:
        return
    world = min(gpus, len(pending))
    ctx = mp.spawn(worker, args=(world, pending, paths, batches, limit), nprocs=world, join=False)
    waiting = dict(pending)
    try:
        while True:
            done = ctx.join(timeout=2)
            for path, task in list(waiting.items()):
                if path.exists():
                    on_finished(path, task)
                    del waiting[path]
            if done:
                break
        if waiting:
            raise RuntimeError(f"Missing reports: {list(waiting)}")
    finally:
        for p in ctx.processes:
            if p.is_alive():
                p.terminate()
                p.join()


def recover(run_path, root, expected):
    import wandb

    from .phase1_stats import read_report

    source = wandb.Api().run(run_path)
    for remote in source.files():
        if remote.name not in expected:
            continue
        dest = root / remote.name
        if dest.exists():
            continue
        staging = root / "recovery"
        remote.download(root=str(staging), replace=True).close()
        tmp = staging / remote.name
        read_report(tmp, expected[remote.name])
        tmp.replace(dest)
        print(f"Recovered {dest.name}")


def archive(root, jobs):
    target = root.parent / "phase1-results.tar.gz"
    temp = target.with_suffix(".tmp")
    with tarfile.open(temp, "w:gz") as tar:
        for path in [
            root / name for name in ("design.json", "measurements.csv.gz", "summary.csv", "completed.json")
        ] + [path for path, _ in jobs]:
            tar.add(path, arcname=f"phase1/{path.name}", recursive=False)
    temp.replace(target)
    print(f"Phase 1 complete. Download {target}", flush=True)


def run(args):
    import pyarrow.parquet as pq
    import torch
    import transformers
    from huggingface_hub import HfApi

    from .phase1_loss import objectives
    from .phase1_stats import DRAWS, consolidate, read_report

    gpus = torch.cuda.device_count()
    if gpus not in (1, 2):
        raise SystemExit(f"Expose one or two GPUs via CUDA_VISIBLE_DEVICES, found {gpus}")
    for i in range(gpus):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}", flush=True)
        torch.ones(1, device=f"cuda:{i}", dtype=torch.bfloat16).item()
    home = args.output.resolve()
    prepare(home / "data")

    def prompts(split):
        return pq.read_table(home / "data" / f"{split}.parquet", columns=["prompt"])["prompt"].to_pylist()

    messages = prompts("train")
    indices = prompt_batches(messages, prompts("test"))
    batches = [[messages[i] for i in batch] for batch in indices]
    root = home / "study"
    design = dict(
        version=1,
        seed=SEED,
        dataset=HASHES,
        indices=indices,
        sources=SOURCES["3b"],
        hub=HUB,
        revision=REVISION,
        students=STUDENTS,
        objectives=objectives(),
        draws=DRAWS,
        rollouts=8,
        repeats=2,
        max_tokens=1024,
        generation=dict(temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0),
        parameters=dict(final="final_norm", early=[0, 1], middle=[18, 19], late=[34, 35]),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
    )
    digest = hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()
    manifest = root / "design.json"
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(design)):
        raise ValueError("Incompatible Phase 1 directory. Select a new --output.")
    write_json(manifest, design)
    jobs = [job for name in args.students for job in tasks(root, name, digest)]
    if args.resume_run:
        recover(args.resume_run, root, {p.name: t for p, t in jobs})
    print("Restoring pinned base and specialists...", flush=True)
    paths = restore(home / "models", sources=SOURCES["3b"])
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
    info = None
    if args.mode == "all" and any(STUDENTS[t["student"]] and not p.exists() for p, t in jobs):
        info = HfApi(token=False).model_info(HUB, revision=REVISION, files_metadata=True)
        for role in args.students:
            if prefix := STUDENTS[role]:
                student_files(info, prefix)
    smoke = tasks(home / "smoke", "base", digest, True)
    execute(smoke, dict(paths, student=paths["base"]), [batches[0][:2]], 32, gpus, read_report)
    for path, task in smoke:
        read_report(path, task)
    print("GPU smoke passed.", flush=True)
    if args.mode == "smoke":
        return
    tracking = None
    if not args.no_wandb:
        import wandb

        rid = root / "run-id"
        if not rid.exists():
            rid.write_text(uuid4().hex)
        tracking = wandb.init(
            project=os.getenv("WANDB_PROJECT", "c-mopd"),
            name="phase1-3b",
            group="phase1-3b",
            id=rid.read_text(),
            resume="allow",
            dir=str(home),
            config=design,
        )
        print(f"Recovery ID: {tracking.entity}/{tracking.project}/{tracking.id}", flush=True)
        tracking.save(str(manifest), base_path=str(root), policy="now")

    def publish(path, task):
        rows = read_report(path, task)
        if tracking:
            tracking.save(str(path), base_path=str(root), policy="now")
            metrics = {
                f"{task['student']}/{r['objective']}/reduction_R{r['responses']}": r["reduction"]
                for r in rows
                if r["section"] == "all" and r["route"] == "prompt" and r["panel"] == "fixed_prompts"
            }
            tracking.log(dict(metrics, batch=task["batch"], repeat=task["repeat"]))

    try:
        for name in args.students:
            current = tasks(root, name, digest)
            for path, task in current:
                if path.exists():
                    publish(path, task)
            if all(p.exists() for p, _ in current):
                continue
            print(f"Starting {name} on {gpus} GPU(s)", flush=True)
            student = paths["base"]
            if prefix := STUDENTS[name]:
                student = download_student(home / "students", student, prefix, info)
            execute(current, dict(paths, student=student), batches, 1024, gpus, publish)
        consolidate(root, jobs)
        if tracking:
            for name in ("summary.csv", "measurements.csv.gz", "completed.json"):
                tracking.save(str(root / name), base_path=str(root), policy="now")
    except BaseException:
        if tracking:
            tracking.finish(exit_code=1)
        raise
    if tracking:
        tracking.finish()
    archive(root, jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "smoke", "all"), nargs="?", default="plan")
    parser.add_argument("--students", nargs="+", choices=list(STUDENTS), default=list(STUDENTS))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/phase1"))
    parser.add_argument("--resume-run", metavar="ENTITY/PROJECT/RUN_ID")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    if len(set(args.students)) != len(args.students):
        parser.error("Duplicate students")
    if args.mode == "smoke" and args.resume_run:
        parser.error("Recovery is for the full study only")
    if args.mode == "plan":
        print("Frozen 3B, two seed-42 teachers. Eight 32-prompt batches x two draws x eight responses.")
        for name in args.students:
            print(name, STUDENTS[name] or SOURCES["3b"]["base"])
        print(f"{len(args.students) * 4096} generated responses, 14 objectives, no training.")
        return
    run(args)


if __name__ == "__main__":
    main()
