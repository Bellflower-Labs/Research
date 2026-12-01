"""Train and evaluate matched FineWeb-Edu depth-12 variants."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile

import torch

from nanochat.miniseries_replay import BATCH_TOKENS, STEPS, sha256


REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
BASE = ROOT / "base"
RESULTS = ROOT / "results"
REPLAY = BASE / "jan7_d12_replay.npy"
BUNDLE_SHA = "90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200"
MODELS = {
    "stock": (3072, 0, 887097888),
    "gated_half": (1440, 64, 716786208),
    "gated_third": (952, 64, 660568608),
}
FOLLOWUP_MODELS = {
    "gated_half_16": (1440, 16, None),
    "gated_third_16": (952, 16, None),
    "gated_stock_16": (3032, 16, None),
    "gated_stock_64": (2918, 64, None),
}
FIXED_FILTER_TAG = "gated_stock_16_fixed"
REPEAT_TAGS = ("stock", "gated_stock_16", "gated_stock_64")
PROBE_UPDATES = 11
WARMUP_UPDATES = 3


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def run_env(tag, environment):
    base = RESULTS / tag / "base"
    base.mkdir(parents=True, exist_ok=True)
    for name in ("base_data", "tokenizer", "eval_bundle"):
        link = base / name
        if not link.exists():
            link.symlink_to(BASE / name, target_is_directory=True)
    return {**environment, "NANOCHAT_BASE_DIR": str(base)}


def train_flags(tag, batch, iterations=STEPS):
    hidden, experts, _ = MODELS[tag]
    flags = [
        "--device-type=cuda", "--depth=12", "--window-pattern=L",
        f"--device-batch-size={batch}", f"--total-batch-size={BATCH_TOKENS}",
        f"--num-iterations={iterations}", "--seed=42", "--core-metric-every=-1",
        "--sample-every=-1", f"--replay-npy={REPLAY}", f"--results-dir={RESULTS}",
        f"--mlp-hidden={hidden}", f"--n-experts={experts}", "--experts-per-token=2",
        "--mask-density=0.25", "--eval-tokens=5242880",
    ]
    if tag == FIXED_FILTER_TAG:
        flags.append("--fixed-masks")
    return flags


def spawn(stack, module, flags, tag, environment, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    handle = stack.enter_context(log.open("a", encoding="utf-8", buffering=1))
    args = [sys.executable, "-u", "-m", module, *flags]
    print(f"\n$ {' '.join(args)}", file=handle)
    print(f"{tag}: {module} → {log}", flush=True)
    return subprocess.Popen(args, cwd=REPO, env=run_env(tag, environment), stdout=handle, stderr=subprocess.STDOUT)


def check_group(jobs):
    for tag, job in jobs.items():
        status = job.poll()
        if status not in (None, 0):
            raise RuntimeError(f"{tag} exited with status {status}. See {RESULTS / tag}.")


def drain_group(jobs):
    while any(job.poll() is None for job in jobs.values()):
        check_group(jobs)
        time.sleep(0.2)
    check_group(jobs)


def stop_group(jobs):
    for job in jobs.values():
        if job.poll() is None:
            job.terminate()
    for job in jobs.values():
        job.wait()


def probe(label, members, batch, environment):
    folder = RESULTS / "probes" / label
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder, prefix="barrier-") as temp, ExitStack() as stack:
        barrier = Path(temp)
        names = {member: f"probe_{label}_{member}" for member in members}
        logs = {member: folder / f"{member}.log" for member in members}
        jobs = {}
        try:
            for member in members:
                tag = names[member]
                flags = train_flags(member, batch) + [
                    f"--model-tag={tag}", "--eval-every=-1", f"--probe-updates={PROBE_UPDATES}",
                    f"--probe-barrier={barrier}",
                ]
                jobs[tag] = spawn(stack, "scripts.base_train", flags, member, environment, logs[member])
            deadline = time.monotonic() + 480
            while not all((barrier / tag).exists() for tag in names.values()):
                check_group(jobs)
                if time.monotonic() > deadline or any(job.poll() is not None for job in jobs.values()):
                    raise RuntimeError(f"Probe {label} did not reach its warm-up barrier")
                time.sleep(0.2)
            started = time.monotonic()
            (barrier / "start").touch()
            drain_group(jobs)
            elapsed = time.monotonic() - started
        finally:
            stop_group(jobs)
    stats = {}
    for member, log in logs.items():
        content = log.read_text()
        rates = [int(value.replace(",", "")) for value in re.findall(r"tok/sec: ([\d,]+)", content)]
        peak = re.findall(r"Probe peak memory usage: ([\d.]+)MiB", content)
        stats[member] = {"tokens_per_second": statistics.median(rates[-(PROBE_UPDATES-WARMUP_UPDATES):]),
                         "peak_allocated_mib": float(peak[-1])}
    updates = PROBE_UPDATES - WARMUP_UPDATES
    effective_flops = sum(MODELS[m][2] for m in members) * updates * BATCH_TOKENS / elapsed
    result = {"probe": label, "members": list(members), "batch": batch,
              "seconds": elapsed, "combined_tokens_per_second": len(members)*updates*BATCH_TOKENS/elapsed,
              "effective_tflops_per_second": effective_flops/1e12, "models": stats}
    print(json.dumps(result), flush=True)
    return result


def choose_schedule(normal, mps):
    path = RESULTS / "throughput.json"
    if path.exists():
        return json.loads(path.read_text())["selected"]
    records = {}
    cases = [
        ("solo16", ("stock",), 16, normal),
        ("solo32", ("stock",), 32, normal),
        ("pair16", ("gated_half", "gated_third"), 16, mps),
        ("trio8", tuple(MODELS), 8, mps),
    ]
    for label, members, batch, environment in cases:
        try:
            records[label] = probe(label, members, batch, environment)
        except RuntimeError as exc:
            print(f"Probe {label} failed: {exc}", flush=True)
    best_solo = max(
        (records[label] for label in ("solo16", "solo32") if label in records),
        key=lambda row: row["effective_tflops_per_second"],
    )
    work = sum(model[2] for model in MODELS.values())
    total_tokens = STEPS * BATCH_TOKENS
    solo_rate = best_solo["effective_tflops_per_second"] * 1e12
    candidates = [
        (work * total_tokens / solo_rate,
         [{"members": [tag], "batch": best_solo["batch"], "mps": False} for tag in MODELS]),
    ]
    if "pair16" in records and "solo16" in records:
        stock_seconds = MODELS["stock"][2] * total_tokens / (records["solo16"]["effective_tflops_per_second"] * 1e12)
        gates = MODELS["gated_half"][2] + MODELS["gated_third"][2]
        gate_seconds = gates * total_tokens / (records["pair16"]["effective_tflops_per_second"] * 1e12)
        candidates.append((stock_seconds + gate_seconds, [
            {"members": ["stock"], "batch": 16, "mps": False},
            {"members": ["gated_half", "gated_third"], "batch": 16, "mps": True},
        ]))
    if "trio8" in records:
        candidates.append((work * total_tokens / (records["trio8"]["effective_tflops_per_second"] * 1e12), [
            {"members": list(MODELS), "batch": 8, "mps": True},
        ]))
    projected, schedule = min(candidates, key=lambda row: row[0])
    save_json(path, {"probes": records, "projected_steady_training_seconds": projected, "selected": schedule})
    print(f"Selected schedule: {schedule}. Projected steady training {projected/3600:.2f} hours.", flush=True)
    return schedule


def train_wave(wave, environment, *, final_step=STEPS, repeat_from=None):
    jobs = {}
    with ExitStack() as stack:
        try:
            for tag in wave["members"]:
                base = RESULTS / tag / "base" / "base_checkpoints" / tag
                checkpoints = sorted(base.glob("meta_*.json"))
                step = int(checkpoints[-1].stem.split("_")[-1]) if checkpoints else (STEPS if repeat_from else 0)
                if step >= final_step:
                    continue
                flags = train_flags(tag, wave["batch"], final_step) + [
                    f"--model-tag={tag}", "--eval-every=400", "--save-every=250",
                ]
                if repeat_from:
                    flags.append(f"--repeat-replay-from={repeat_from}")
                if step:
                    flags.append(f"--resume-from-step={step}")
                jobs[tag] = spawn(stack, "scripts.base_train", flags, tag, environment, RESULTS / tag / "train.log")
            drain_group(jobs)
        finally:
            stop_group(jobs)


def evaluate(tag, environment, step=STEPS):
    folder = RESULTS / tag
    score_path = folder / ("score.json" if step == STEPS else f"score_{step:06d}.json")
    if score_path.exists():
        return json.loads(score_path.read_text())
    model_path = folder / "base" / "base_checkpoints" / tag / f"model_{step:06d}.pt"
    if not model_path.is_file():
        raise FileNotFoundError(model_path)
    with ExitStack() as stack:
        flags = [
            "--device-type=cuda", f"--model-tag={tag}", f"--step={step}", "--device-batch-size=8",
            "--eval=core,bpb,sample", "--max-per-task=-1", "--split-tokens=20971520",
            f"--output-dir={folder}",
        ]
        log = folder / ("base_eval.log" if step == STEPS else f"base_eval_{step:06d}.log")
        job = spawn(stack, "scripts.base_eval", flags, tag, environment, log)
        if job.wait():
            raise RuntimeError(f"Benchmark failed for {tag}. See {log}")
    with (folder / f"base_model_{step:06d}.csv").open(newline="") as file:
        rows = list(csv.reader(file))[1:]
    if len(rows) != 23 or rows[-1][0].strip() != "CORE":
        raise ValueError(f"{tag} benchmark did not finish the 22 CORE tasks")
    progress_csv = folder / "progress.csv"
    with progress_csv.open(newline="") as file:
        progress = list(csv.DictReader(file))[-1]
    if int(progress["step"]) != step:
        raise ValueError(f"Validation for {tag} did not reach the final update")
    text = log.read_text()
    hidden, experts, _ = MODELS[tag]
    mlp_parameters = 2 * 768 * hidden + experts * 768
    if tag != FIXED_FILTER_TAG:
        mlp_parameters += experts * hidden
    score = {
        "model": tag, "steps": step, "training_tokens": step * BATCH_TOKENS,
        "mlp_parameters_per_layer": mlp_parameters,
        "parameters": 286261730 + 12 * (mlp_parameters - 4718592),
        "train_bpb": float(re.findall(r"^train bpb: ([\d.]+)", text, re.M)[-1]),
        "val_bpb": float(re.findall(r"^val bpb: ([\d.]+)", text, re.M)[-1]),
        "core": float(rows[-1][2]),
        "core_tasks": 22, "core_max_per_task": -1, "bpb_tokens_per_split": 20971520,
        "final_gate_metrics": {key: float(progress[key]) for key in
            ("density_mean", "overlap_mean", "dead_expert_share", "active_share", "val_bpb_soft")
            if progress[key]},
    }
    save_json(score_path, score)
    return score


def run_followup(baselines, manifest, batch, environment):
    if baselines["replay"] != manifest:
        raise ValueError("Follow-up replay differs from the original campaign")
    count = len(FOLLOWUP_MODELS)
    if torch.cuda.device_count() < count:
        raise RuntimeError(f"The follow-up requires {count} CUDA GPUs visible on one node")
    visible = environment.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",")[:count] if visible else [str(i) for i in range(count)]

    def train_and_evaluate(tag, device):
        model_env = {**environment, "CUDA_VISIBLE_DEVICES": device}
        train_wave({"members": [tag], "batch": batch}, model_env)
        return evaluate(tag, model_env)

    with ThreadPoolExecutor(max_workers=count) as executor:
        jobs = [executor.submit(train_and_evaluate, tag, device)
                for tag, device in zip(FOLLOWUP_MODELS, devices, strict=True)]
        return [job.result() for job in jobs]


def archive_followup():
    files = [RESULTS / "comparison.json", RESULTS / "code_revision.txt", REPLAY.with_suffix(".json"),
             BASE / "tokenizer" / "tokenizer.pkl", BASE / "tokenizer" / "token_bytes.pt"]
    for tag in FOLLOWUP_MODELS:
        folder = RESULTS / tag
        checkpoint = folder / "base" / "base_checkpoints" / tag
        files.extend(folder / name for name in
                     ("score.json", "progress.csv", "base_eval.log", f"base_model_{STEPS:06d}.csv"))
        files.extend(checkpoint / name for name in
                     (f"model_{STEPS:06d}.pt", f"optim_{STEPS:06d}_rank0.pt", f"meta_{STEPS:06d}.json"))
    entries = [{"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha256(path)}
               for path in files]
    save_json(RESULTS / "archive_manifest.json", {"files": entries})


def repeat_replay(reference_path, stock_checkpoint, manifest, batch, environment):
    baselines = json.loads(reference_path.read_text())
    if baselines["replay"] != manifest:
        raise ValueError("Second pass requires the exact first-pass replay")
    before = {model["model"]: model for model in baselines["models"]}
    sources = {"stock": stock_checkpoint}
    sources.update({
        tag: reference_path.parent / tag / "base" / "base_checkpoints" / tag
        for tag in REPEAT_TAGS if tag != "stock"
    })
    for tag in REPEAT_TAGS:
        if before[tag]["steps"] != STEPS or before[tag]["training_tokens"] != STEPS * BATCH_TOKENS:
            raise ValueError(f"{tag} did not complete the matched first replay")
        for name in (f"meta_{STEPS:06d}.json", f"model_{STEPS:06d}.pt", f"optim_{STEPS:06d}_rank0.pt"):
            if not (sources[tag] / name).is_file():
                raise FileNotFoundError(sources[tag] / name)
    results = [{"model": tag, "passes": [before[tag]]} for tag in REPEAT_TAGS]
    for passes in (2, 3):
        step = passes * STEPS
        for model in results:
            tag = model["model"]
            train_wave({"members": [tag], "batch": batch}, environment, final_step=step, repeat_from=sources[tag])
            model["passes"].append(evaluate(tag, environment, step))
        save_json(RESULTS / "comparison.json", {"replay": manifest, "completed_passes": passes, "models": results})
        print(f"Verified benchmark results after {passes} replay passes.", flush=True)


def main():
    global ROOT, BASE, RESULTS, REPLAY
    parser = argparse.ArgumentParser(description=__doc__)
    campaign = parser.add_mutually_exclusive_group()
    campaign.add_argument("--follow-up", type=Path, metavar="COMPARISON",
                          help="run the expert-count follow-up against an archived comparison")
    campaign.add_argument("--fixed-filter", type=Path, metavar="COMPARISON",
                          help="train the fixed-mask stock-size 16-expert arm against an archived comparison")
    campaign.add_argument("--repeat-replay", type=Path, metavar="COMPARISON",
                          help="benchmark dense and learned-mask stock-size models after two and three passes")
    parser.add_argument("--stock-checkpoint", type=Path, metavar="DIRECTORY",
                        help="archived dense stock checkpoint directory for --repeat-replay")
    parser.add_argument("--device-batch-size", type=int, choices=(1, 2, 4, 8, 16, 32), default=16,
                        help="follow-up training sequences per GPU microbatch")
    args = parser.parse_args()
    if bool(args.repeat_replay) != bool(args.stock_checkpoint):
        parser.error("--repeat-replay and --stock-checkpoint must be used together")
    if args.follow_up:
        MODELS.update(FOLLOWUP_MODELS)
    if args.repeat_replay:
        MODELS.update({tag: FOLLOWUP_MODELS[tag] for tag in REPEAT_TAGS if tag != "stock"})
    if args.fixed_filter:
        MODELS[FIXED_FILTER_TAG] = FOLLOWUP_MODELS["gated_stock_16"]
    if args.follow_up or args.fixed_filter or args.repeat_replay:
        ROOT = ROOT / "fineweb-followup"
        BASE = ROOT / "base"
        RESULTS = ROOT / ("repeat-results" if args.repeat_replay else "results")
        REPLAY = BASE / "jan7_d12_replay.npy"

    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / ".fineweb.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sha256(BASE / "eval_bundle.zip") != BUNDLE_SHA:
            raise ValueError("The local evaluation zip differs from Run A’s bundle")
        if not (BASE / "eval_bundle" / "core.yaml").is_file():
            with zipfile.ZipFile(BASE / "eval_bundle.zip") as zip_file:
                zip_file.extractall(BASE)
        manifest = json.loads(REPLAY.with_suffix(".json").read_text())
        if manifest["replay_sha256"] != sha256(REPLAY):
            raise ValueError("The replay file differs from its prepared digest")
        if manifest["tokenizer_sha256"] != sha256(BASE / "tokenizer" / "tokenizer.pkl"):
            raise ValueError("The tokenizer differs from the one used to prepare the replay")
        normal = {**os.environ, "OMP_NUM_THREADS": "1", "TORCHINDUCTOR_COMPILE_THREADS": "4",
                  "TORCHINDUCTOR_CACHE_DIR": str(ROOT / "inductor"),
                  "TRITON_CACHE_DIR": str(ROOT / "triton")}
        if args.repeat_replay:
            repeat_replay(args.repeat_replay.resolve(), args.stock_checkpoint.resolve(), manifest,
                          args.device_batch_size, normal)
            return
        if args.fixed_filter:
            baselines = json.loads(args.fixed_filter.read_text())
            if baselines["replay"] != manifest:
                raise ValueError("Fixed-filter replay differs from the learned-mask run")
            reference = next(model for model in baselines["models"] if model["model"] == "gated_stock_16")
            train_wave({"members": [FIXED_FILTER_TAG], "batch": args.device_batch_size}, normal)
            score = evaluate(FIXED_FILTER_TAG, normal)
            save_json(RESULTS / "fixed_filter_comparison.json", {"replay": manifest, "models": [reference, score]})
            print(json.dumps(score, indent=2), flush=True)
            return
        if args.follow_up:
            baselines = json.loads(args.follow_up.read_text())
            scores = run_followup(baselines, manifest, args.device_batch_size, normal)
            save_json(RESULTS / "comparison.json", {"replay": manifest, "models": baselines["models"] + scores})
            archive_followup()
            print(json.dumps(scores, indent=2), flush=True)
            return
        with tempfile.TemporaryDirectory(dir=ROOT, prefix="mps-") as directory:
            mps = {**normal, "CUDA_MPS_PIPE_DIRECTORY": directory, "CUDA_MPS_LOG_DIRECTORY": directory}
            subprocess.run(["nvidia-cuda-mps-control", "-d"], env=mps, check=True)
            try:
                schedule = choose_schedule(normal, mps)
                for wave in schedule:
                    train_wave(wave, mps if wave["mps"] else normal)
                with ThreadPoolExecutor(max_workers=3) as executor:
                    jobs = [executor.submit(evaluate, tag, mps) for tag in MODELS]
                    scores = [job.result() for job in jobs]
                save_json(RESULTS / "comparison.json", {"replay": manifest, "models": scores})
                print(json.dumps(scores, indent=2), flush=True)
            finally:
                subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=mps, check=True)


if __name__ == "__main__":
    main()
