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
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from .experiments import PROMPT_RUNS
from .pb import SOURCES
from .publish import MODEL_FILES
from .restore import check_model, restore, write_json
from .run import HASHES, prepare

HUB = "oldpilluwu/c-mopd-pb-recovery-v1"
REVISION = "6faaf5c4095c3eee294b36f97c8f58d1cc3e2e4c"
# Standalone exports with known upload receipts. Resolve the other private seed-42
# revisions once, before the first rollout, and keep them in the study design.
RECEIPTS = {
    "smopd-reverse-42": "a313ab8523096267004ad17ea9017ee3f0b77da8",
    "gdpo-43": "81ed045a69a60e2e58ace514efe0968764f1a8bc",
    "smopd-forward-43": "12396912a09b21ae0514144d971ce455829517a9",
    "mopd-forward-43": "c5b82dae7c60f946fb7ae8fd25dfa961b33a9474",
    "mopd-reverse-43": "80ef3abb095f1b5073475383606cfae3a90c3fe7",
    "smopd-reverse-43": "c9fc5fa1995488ff5d30d8d09e9931362f07c669",
}
EXPORTS = {
    "gdpo": "baseline-balanced-gdpo",
    "smopd-forward": "smopd-forward-kl-full-vocab",
    "mopd-forward": "rollout-balanced-forward-kl-full-vocab",
    "smopd-reverse": "smopd-logit-fusion-reverse-kl-top16",
    "mopd-reverse": "rollout-balanced-reverse-kl-top16",
}


def catalog():
    students = {"base": None}
    for seed in (42, 43):
        for method, export in EXPORTS.items():
            name = f"{method}-{seed}"
            repo = f"oldpilluwu/c-mopd-3b-student-{export}-seed-{seed}"
            students[name] = (repo, RECEIPTS.get(name), "")
        for run in PROMPT_RUNS:
            name = f"pb-{'reverse' if run.reverse else 'forward'}-{seed}"
            prefix = f"3b/study/seed_{seed}/{run.name}/global_step_150/actor/huggingface"
            students[name] = (HUB, REVISION, prefix)
    return students


STUDENTS = catalog()


@dataclass(frozen=True)
class Study:
    students: tuple[str, ...]
    sweep: tuple[str, ...]
    repeats: int


FOCUSED = Study(
    students=("base", "gdpo-42", "smopd-forward-42", "mopd-forward-42", "pb-forward-42"),
    sweep=("pb-forward-42",),
    repeats=1,
)
EXHAUSTIVE = Study(
    students=tuple(STUDENTS),
    sweep=("base", *(f"{m}-{d}-42" for d in ("forward", "reverse") for m in ("smopd", "mopd", "pb"))),
    repeats=2,
)
TABLES = ("measurements.csv.gz", "summary.csv", "experiment_a.csv", "experiment_b.csv", "completed.json")
SEED = 20270102


def student_files(info, prefix, revision):
    files = {}
    folder = f"{prefix}/" if prefix else ""
    for f in info.siblings:
        if not f.rfilename.startswith(folder):
            continue
        name = f.rfilename.removeprefix(folder)
        if name in MODEL_FILES or (Path(name).name == name and name.endswith(".safetensors")):
            if not f.size:
                raise ValueError(f"Missing size for {folder}{name}")
            files[name] = dict(bytes=f.size, sha256=f.lfs.sha256 if f.lfs else None)
    if (
        not revision
        or info.sha != revision
        or not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= files.keys()
    ):
        raise ValueError(f"Missing pinned student export {prefix}")
    weights = {name for name in files if name.endswith(".safetensors")}
    shards = {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}
    if weights != {"model.safetensors"} and (weights != shards or "model.safetensors.index.json" not in files):
        raise ValueError(f"Missing student weights in {prefix}")
    if any(not files[name]["sha256"] for name in weights):
        raise ValueError(f"Missing student weight hashes in {prefix}")
    return files


def resolve_students(api, names, previous):
    """Preflight private and public access before spending GPU time. Pin all downloads."""
    cache, resolved = {}, {}
    for name in names:
        if name == "base":
            continue
        repo, revision, prefix = STUDENTS[name]
        revision = revision or previous.get(name, {}).get("revision") or "main"
        if (repo, revision) not in cache:
            cache[repo, revision] = api.model_info(repo, revision=revision, files_metadata=True)
        info = cache[repo, revision]
        if revision == "main":
            revision = info.sha
        files = student_files(info, prefix, revision)
        resolved[name] = dict(repo=repo, revision=revision, prefix=prefix, files=files)
        print(f"Verified {name} at {repo}@{revision}/{prefix}", flush=True)
    return resolved


def download_student(folder, base, spec, token):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    prefix, files = spec["prefix"], spec["files"]
    snapshot_download(
        spec["repo"],
        revision=spec["revision"],
        allow_patterns=[f"{prefix}/{k}" if prefix else k for k in files],
        local_dir=folder,
        token=token,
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


def tasks(root, student, digest, smoke=False, *, study=FOCUSED):
    # Exercise both GPUs and the full loss set on the base smoke test.
    if smoke:
        study = EXHAUSTIVE
    return [
        (
            root / f"{student}-b{batch}-rep{rep}.json.gz",
            dict(design=digest, student=student, batch=batch, repeat=rep, smoke=smoke, sweep=student in study.sweep),
        )
        for batch in range(1 if smoke else 8)
        for rep in range(study.repeats)
    ]


def group_seed(task, index):
    # Preserve the original first draw even when dropping the second one.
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
                grad, mass = measure(student, teachers, params, ids, length, sweep=identity["sweep"])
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
            sweep=identity["sweep"],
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


def recover(source, root, expected):
    from .phase1_stats import read_report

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
        for path in [root / name for name in ("design.json", *TABLES)] + [path for path, _ in jobs]:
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

    study = args.study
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
    manifest = root / "design.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else {}
    if args.resume_run:
        import wandb

        source = wandb.Api().run(args.resume_run)
        previous = previous or source.config
    print("Checking Hugging Face access and checkpoint files...", flush=True)
    token = os.environ.get("HF_TOKEN") or True
    students = resolve_students(HfApi(token=token), args.students, previous.get("students", {}))
    design = dict(
        version=2,
        seed=SEED,
        dataset=HASHES,
        indices=indices,
        sources=SOURCES["3b"],
        students=students,
        experiment_a=dict(checkpoints=args.students, objectives=objectives(False)),
        experiment_b=dict(checkpoints=[s for s in args.students if s in study.sweep], objectives=objectives()),
        draws=DRAWS,
        rollouts=8,
        repeats=study.repeats,
        max_tokens=1024,
        generation=dict(temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0),
        parameters=dict(final="final_norm", early=[0, 1], middle=[18, 19], late=[34, 35]),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
    )
    digest = hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(design)):
        raise ValueError("Incompatible Phase 1 directory. Select a new --output.")
    write_json(manifest, design)
    scheduled = {name: tasks(root, name, digest, study=study) for name in args.students}
    jobs = [job for group in scheduled.values() for job in group]
    if args.resume_run:
        recover(source, root, {p.name: t for p, t in jobs})
    print("Restoring pinned base and specialists...", flush=True)
    paths = restore(home / "models", sources=SOURCES["3b"])
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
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
            name="phase1-3b-ab",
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
        for name, current in scheduled.items():
            for path, task in current:
                if path.exists():
                    publish(path, task)
            if all(p.exists() for p, _ in current):
                continue
            scope = "A+B, 14 objectives" if name in study.sweep else "A, 4 objectives"
            print(f"Starting {name} ({scope}) on {gpus} GPU(s)", flush=True)
            # Keep just one student export alongside the shared base and teachers.
            with TemporaryDirectory(dir=home, prefix=f"{name}-") as folder:
                student = paths["base"]
                if name != "base":
                    student = download_student(Path(folder), student, students[name], token)
                execute(current, dict(paths, student=student), batches, 1024, gpus, publish)
        consolidate(root, jobs)
        if tracking:
            for name in TABLES:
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
    parser.add_argument("--students", nargs="+", choices=list(STUDENTS))
    parser.add_argument(
        "--exhaustive", action="store_true", help="Restore the original 15-checkpoint, two-repeat design"
    )
    parser.add_argument("--output", type=Path, default=Path("checkpoints/phase1"))
    parser.add_argument("--resume-run", metavar="ENTITY/PROJECT/RUN_ID")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()
    study = args.study = EXHAUSTIVE if args.exhaustive else FOCUSED
    args.students = args.students or list(study.students)
    if len(set(args.students)) != len(args.students):
        parser.error("Duplicate students")
    if args.mode == "smoke" and args.resume_run:
        parser.error("Recovery is for the full study only")
    count = len(args.students)
    sweep = len(set(args.students).intersection(study.sweep))
    responses = 256 * study.repeats * 8
    backwards = responses * (4 * count + 10 * sweep) * 3
    if args.mode != "smoke":
        print(f"Frozen 3B, 256 unique prompts, {study.repeats} x 8 responses per prompt.")
        print(f"A: {count} x 4 objectives. B: {sweep} x 14 objectives (4 shared).")
        print(
            f"{count * responses} generated responses, {backwards} backward passes, "
            f"{count * 8 * study.repeats} reports, no training."
        )
    if args.mode == "plan":
        for name in args.students:
            print("A+B" if name in study.sweep else "A  ", name, STUDENTS[name] or SOURCES["3b"]["base"])
        return
    run(args)


if __name__ == "__main__":
    main()
