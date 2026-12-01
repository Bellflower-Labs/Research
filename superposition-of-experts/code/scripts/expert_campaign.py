"""Run the pinned nanochat MLP comparison on one CUDA device."""

import argparse
import csv
from dataclasses import dataclass, replace
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys

from tools.plot_progress import plot_progress

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
BASE = ROOT / "base"
RESULTS = ROOT / "results"
CHECKPOINTS = BASE / "base_checkpoints"
STOP = RESULTS / "STOP"
DATASET_REVISION = "915333b4f8b8684f39aeaafea600fea6f43fb703"
UPSTREAM = "a825e63f81e62e2e9fd38655e9b2e39417620545"
SHARDS = [f"shard_{index:05}.parquet" for index in [*range(40), 6542]]
BATCH_TOKENS = 524288
SEQ_LEN = 2048
RATIO = 10.5
STOPPED = 75
interrupted = False


@dataclass(frozen=True)
class Variant:
    tag: str
    hidden: int | None = None
    experts: int = 0
    density: float = 0.25
    top_k: int = 2
    disjoint: bool = False
    seed: int = 42

    def flags(self):
        flags = [f"--model-tag={self.tag}", f"--seed={self.seed}"]
        if self.hidden is not None:
            flags.append(f"--mlp-hidden={self.hidden}")
        if self.experts:
            flags.extend((f"--n-experts={self.experts}", f"--mask-density={self.density}",
                          f"--experts-per-token={self.top_k}"))
        if self.disjoint:
            flags.append("--disjoint-masks")
        return flags

    def mlp_entries(self):
        hidden = self.hidden or 3072
        return 2 * 768 * hidden + self.experts * (768 + hidden)


A = Variant("A_stock")
B = Variant("B_h698", 698)
C = Variant("C_e64_d25", 640, 64)
B2 = Variant("B_h698_seed43", 698, seed=43)
CURVE = Variant("dense_h1396", 1396)
SMOKE = Variant("smoke", 213, 16)


def request_stop(signum, frame):
    global interrupted
    interrupted = True


def ensure_running():
    if interrupted or STOP.exists():
        raise SystemExit(STOPPED)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def invoke(module, flags, log_path, on_line=None):
    ensure_running()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", "-m", module, *flags]
    print(f"{log_path.parent.name}/{log_path.name}: {' '.join(command)}", flush=True)
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        log.write(f"\n$ {' '.join(command)}\n")
        with subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace", start_new_session=True) as child:
            forwarded = False
            for line in child.stdout:
                log.write(line)
                if on_line:
                    on_line(line)
                if interrupted and not forwarded:
                    child.send_signal(signal.SIGTERM)
                    forwarded = True
            return child.wait()


def require_success(status, log_path):
    if status == STOPPED or interrupted or STOP.exists():
        raise SystemExit(STOPPED)
    if status:
        raise RuntimeError(f"Process exited {status}. See {log_path}.")


def checkpoint_step(tag):
    directory = CHECKPOINTS / tag
    for path in sorted(directory.glob("meta_*.json"), reverse=True):
        suffix = path.stem.removeprefix("meta_")
        if (directory / f"model_{suffix}.pt").exists():
            return int(suffix)
    return None


def progress_rows(tag):
    path = RESULTS / tag / "progress.csv"
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def train_flags(variant, batch, steps, smoke=False, probe=False):
    flags = ["--device-type=cuda", "--window-pattern=L", "--core-metric-every=-1", "--sample-every=-1",
             f"--device-batch-size={batch}", f"--results-dir={RESULTS}", *variant.flags()]
    if smoke:
        flags.extend(("--depth=4", "--max-seq-len=512", "--total-batch-size=4096", "--eval-tokens=32768"))
    else:
        flags.extend(("--depth=12", f"--total-batch-size={BATCH_TOKENS}",
                      f"--target-param-data-ratio={RATIO}", "--eval-tokens=5242880"))
    if steps is not None:
        flags.append(f"--num-iterations={steps}")
    flags.extend(("--save-every=100", "--eval-every=-1" if probe else "--eval-every=100"))
    return flags


def train(variant, batch, steps, expected_steps, *, smoke=False, stop_at=None, probe=False):
    tag = variant.tag
    start = checkpoint_step(tag)
    if start == expected_steps:
        return 0
    if start is not None and start > expected_steps:
        raise RuntimeError(f"{tag} has a checkpoint at {start}, expected at most {expected_steps}")
    flags = train_flags(variant, batch, steps, smoke=smoke, probe=probe)
    if start is not None:
        flags.append(f"--resume-from-step={start}")
    log = RESULTS / tag / "train.log"
    owned_stop = False
    telemetry = None
    def watch(line):
        nonlocal owned_stop, telemetry
        if line.startswith("Step ") and " | Validation bpb: " in line:
            plot_progress(RESULTS)
        match = re.match(r"step (\d+)/", line)
        if not match:
            return
        completed = int(match[1]) + 1
        if stop_at == completed and not STOP.exists():
            STOP.touch(exist_ok=False)
            owned_stop = True
        if tag == A.tag and completed >= 2 and telemetry is None:
            gpu_csv = RESULTS / tag / "gpu.csv"
            if not gpu_csv.exists():
                queries = "timestamp,utilization.gpu,memory.used,temperature.gpu,power.draw"
                with gpu_csv.open("w", encoding="utf-8") as file:
                    telemetry = subprocess.Popen(
                        ["timeout", "120", "nvidia-smi", f"--query-gpu={queries}", "--format=csv", "-l", "1"],
                        stdout=file, stderr=subprocess.STDOUT,
                    )
    try:
        status = invoke("scripts.base_train", flags, log, on_line=watch)
    finally:
        if owned_stop:
            STOP.unlink(missing_ok=True)
    if status == STOPPED and owned_stop:
        saved = checkpoint_step(tag)
        if saved is None or not stop_at <= saved < expected_steps:
            raise RuntimeError(f"{tag} stopped without a resumable checkpoint")
        print(f"{tag} stopped at {saved}; resuming the same command", flush=True)
        return train(variant, batch, steps, expected_steps, smoke=smoke)
    if telemetry and telemetry.poll() is None and status:
        telemetry.terminate()
        telemetry.wait()
    if status == 0 and checkpoint_step(tag) != expected_steps:
        raise RuntimeError(f"{tag} exited without the expected step {expected_steps}")
    return status


def remove_checkpoint(tag, keep_model=False):
    directory = CHECKPOINTS / tag
    for prefix in ("optim_",) if keep_model else ("optim_", "model_", "meta_"):
        for path in directory.glob(f"{prefix}*"):
            if path.is_file():
                path.unlink()


def prepare_inputs():
    data_dir = BASE / "base_data_climbmix"
    names = lambda: sorted(path.name for path in data_dir.glob("*.parquet"))
    if names() != SHARDS:
        if set(names()) - set(SHARDS):
            raise RuntimeError(f"Unexpected shards in {data_dir}")
        log = RESULTS / "dataset.log"
        require_success(invoke("nanochat.dataset", ["-n", "40"], log), log)
        if names() != SHARDS:
            raise RuntimeError("Download did not produce the complete pinned shard list")
    tokenizer = BASE / "tokenizer"
    if not all((tokenizer / name).is_file() for name in ("tokenizer.pkl", "token_bytes.pt")):
        log = RESULTS / "tokenizer.log"
        require_success(invoke("scripts.tok_train", ["--train-shards=8"], log), log)
    eval_log = RESULTS / "tokenizer_eval.log"
    if not eval_log.exists():
        require_success(invoke("scripts.tok_eval", [], eval_log), eval_log)


def source_counts():
    path = RESULTS / "source_tokens.csv"
    if not path.exists():
        import pyarrow.parquet as pq
        from nanochat.dataset import DATA_DIR
        from nanochat.tokenizer import get_tokenizer

        tokenizer = get_tokenizer()
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("shard", "documents", "tokens_including_bos"))
            for name in SHARDS:
                ensure_running()
                parquet = pq.ParquetFile(Path(DATA_DIR) / name)
                documents = tokens = 0
                for batch in parquet.iter_batches(batch_size=128, columns=["text"]):
                    texts = batch.column(0).to_pylist()
                    documents += len(texts)
                    tokens += sum(len(t) + 1 for t in tokenizer.encode(texts, num_threads=8))
                writer.writerow((name, documents, tokens))
                file.flush()
        temporary.replace(path)
    with path.open(newline="", encoding="utf-8") as file:
        counts = list(csv.DictReader(file))
    if [row["shard"] for row in counts] != SHARDS:
        raise RuntimeError(f"Incomplete source counts in {path}")
    return sum(int(row["tokens_including_bos"]) for row in counts[:-1])


def stock_horizon():
    import torch
    from nanochat.gpt import GPT, GPTConfig

    with torch.device("meta"):
        stock = GPT(GPTConfig(window_pattern="L"))
    counts = stock.num_scaling_params()
    print(f"Stock depth 12 parameter counts: {counts}", flush=True)
    return int(RATIO * (counts["transformer_matrices"] + counts["lm_head"])) // BATCH_TOKENS


def find_device_batch():
    path = RESULTS / "batch_probe.csv"
    previous = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as file:
            previous = {int(row["batch"]): row["outcome"] for row in csv.DictReader(file)}
    for batch in (32, 16, 8, 4, 2, 1):
        if previous.get(batch) == "pass":
            return batch
        if previous.get(batch) in {"oom", "shared_memory"}:
            continue
        variant = Variant(f".probe_b{batch}")
        log = RESULTS / variant.tag / "train.log"
        # Subsequent updates retain optimizer state and accumulate into existing gradients.
        status = train(variant, batch, 3, 3, probe=True)
        output = log.read_text(encoding="utf-8")
        oom = status != 0 and ("CUDA out of memory" in output or "OutOfMemoryError" in output)
        if not oom:
            require_success(status, log)
        peak = re.findall(r"Peak memory usage: ([0-9.]+)MiB", output)
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if file.tell() == 0:
                writer.writerow(("batch", "outcome", "peak_allocated_mib", "dedicated_gib", "shared_gib", "warm_tok_per_sec"))
            rates = re.findall(r"tok/sec: ([0-9,]+)", output)
            rate = int(rates[-1].replace(",", "")) if rates else ""
            writer.writerow((batch, "oom" if oom else "pass", peak[-1] if peak else "", "", "", rate))
        remove_checkpoint(variant.tag)
        if not oom:
            return batch
    raise RuntimeError(f"Stock depth 12 ran out of CUDA memory at every candidate batch size. See {path}.")


def final_eval(variant, step, smoke=False):
    path = RESULTS / variant.tag
    summary = path / "score.json"
    if summary.exists():
        return read_json(summary)
    shared_core = BASE / "base_eval" / f"base_model_{step:06d}.csv"
    log = path / "base_eval.log"
    for batch in (8, 4, 2, 1):
        # nanochat's CSV name contains only the checkpoint step. Evaluate one tag at a time.
        shared_core.unlink(missing_ok=True)
        if log.exists():
            log.unlink()
        flags = ["--device-type=cuda", f"--model-tag={variant.tag}", f"--step={step}",
                 f"--device-batch-size={batch}", "--max-per-task=50" if smoke else "--max-per-task=-1"]
        if smoke:
            flags.append("--split-tokens=32768")
        status = invoke("scripts.base_eval", flags, log)
        text = log.read_text(encoding="utf-8")
        if status and ("CUDA out of memory" in text or "OutOfMemoryError" in text) and batch > 1:
            continue
        require_success(status, log)
        break
    output_core = path / shared_core.name
    shared_core.replace(output_core)
    with output_core.open(newline="", encoding="utf-8") as file:
        core = next(float(row[2]) for row in csv.reader(file) if row[0].strip() == "CORE")
    bpb = {match[1]: float(match[2]) for match in re.finditer(r"^(train|val) bpb: ([0-9.]+)$", text, re.M)}
    row = progress_rows(variant.tag)[-1]
    score = {
        "tag": variant.tag, "step": step, "tokens_seen": int(row["tokens_seen"]),
        "bpb_train": bpb["train"], "bpb_val": bpb["val"], "core": core,
        "core_max_per_task": 50 if smoke else -1,
        "bpb_split_tokens": 32768 if smoke else 40 * BATCH_TOKENS,
        "progress": {key: float(row[key]) for key in
                     ("hours", "val_bpb", "val_loss", "val_acc", "cropped_tokens", "density_mean",
                      "dead_expert_share", "active_share", "overlap_mean", "val_bpb_soft") if row[key]},
    }
    if not smoke:
        score["mlp_weights_per_layer"] = variant.mlp_entries()
        score["mlp_trainable_weights_per_layer"] = variant.mlp_entries() - (
            variant.experts * variant.hidden if variant.disjoint else 0
        )
    write_json(summary, score)
    return score


def run_smoke():
    log = RESULTS / SMOKE.tag / "train.log"
    summary = RESULTS / SMOKE.tag / "score.json"
    if summary.exists():
        return read_json(summary)
    status = train(SMOKE, 8, 200, 200, smoke=True,
                   stop_at=40 if checkpoint_step(SMOKE.tag) is None else None)
    require_success(status, log)
    score = final_eval(SMOKE, 200, smoke=True)
    plot_progress(RESULTS)
    remove_checkpoint(SMOKE.tag)
    return score


def complete_full(variant, batch, iterations):
    path = RESULTS / variant.tag
    if not (path / "score.json").exists():
        steps = None if variant == A else iterations
        require_success(train(variant, batch, steps, iterations), path / "train.log")
    score = final_eval(variant, iterations)
    remove_checkpoint(variant.tag, keep_model=variant.experts > 0)
    plot_progress(RESULTS)
    return score


def complete_short(variant, batch, iterations):
    path = RESULTS / variant.tag
    if not (path / "screen.json").exists():
        require_success(train(variant, batch, iterations, iterations), path / "train.log")
        row = progress_rows(variant.tag)[-1]
        if int(row["step"]) != iterations:
            raise RuntimeError(f"Missing final screening evaluation for {variant.tag}")
        write_json(path / "screen.json", {
            "tag": variant.tag, "bpb": float(row["val_bpb"]),
            "tokens_seen": int(row["tokens_seen"]),
            "mlp_entries": variant.mlp_entries(),
        })
    remove_checkpoint(variant.tag)
    plot_progress(RESULTS)
    return read_json(path / "screen.json")



def grid():
    for experts, hidden in ((16, 683), (64, 640), (256, 488)):
        yield Variant(f"short_e{experts}_disjoint", hidden, experts, top_k=experts // 4, disjoint=True)
        for suffix, density in (("125", 0.125), ("25", 0.25), ("50", 0.5)):
            yield Variant(f"short_e{experts}_d{suffix}", hidden, experts, density)


def screen(batch, iterations):
    short_a = complete_short(replace(A, tag="short_A_stock"), batch, iterations)
    short_b = complete_short(replace(B, tag="short_B_h698"), batch, iterations)
    short_b2 = complete_short(replace(B2, tag="short_B_h698_seed43"), batch, iterations)
    noise = abs(short_b["bpb"] - short_b2["bpb"])
    cells = list(grid())
    ranked = sorted(((v, complete_short(v, batch, iterations)) for v in cells),
                    key=lambda result: (result[1]["bpb"], result[0].tag))
    controls = [short_a, short_b, short_b2]
    followups = []
    if short_b["bpb"] - ranked[0][1]["bpb"] <= 2 * noise:
        best_learned = next(variant for variant, _ in ranked if not variant.disjoint)
        for k in (1, 4):
            variant = replace(best_learned, tag=f"{best_learned.tag}_k{k}", top_k=k)
            followups.append((variant, complete_short(variant, batch, iterations)))
        candidates = sorted([*ranked, *followups], key=lambda result: (result[1]["bpb"], result[0].tag))
    else:
        candidates = ranked
    selected = (
        [replace(v, tag=v.tag.replace("short_", "full_", 1)) for v, _ in candidates[:2]]
        if short_b["bpb"] - candidates[0][1]["bpb"] > 2 * noise else []
    )
    write_json(RESULTS / "screening.json", {
        "short_steps": iterations, "bpb_noise": noise,
        "required_improvement_over_short_B": 2 * noise,
        "controls": controls, "grid_by_bpb": [score for _, score in ranked],
        "top_k_followups": [score for _, score in followups],
        "full_length_picks": [v.tag for v in selected],
    })
    return selected


def packing_factor(c, dense):
    bpbs = [run["bpb_val"] for run in dense]
    weights = [run["mlp_weights_per_layer"] for run in dense]
    numerator, divisor = c["bpb_val"], c["mlp_weights_per_layer"]
    if not all(left > right for left, right in zip(bpbs, bpbs[1:])):
        return {"status": "dense scores are not strictly decreasing with width"}
    if numerator > bpbs[0]:
        return {"upper_bound": weights[0] / divisor}
    if numerator < bpbs[-1]:
        return {"lower_bound": weights[-1] / divisor}
    for index, (left, right) in enumerate(zip(bpbs, bpbs[1:])):
        if right <= numerator <= left:
            fraction = (left - numerator) / (left - right)
            equivalent = weights[index] + fraction * (weights[index + 1] - weights[index])
            return {"equivalent_dense_weights_per_layer": equivalent, "factor": equivalent / divisor}
    raise AssertionError("Measured packing curve did not bracket the gated score")


def campaign():
    prepare_inputs()
    run_smoke()
    batch = find_device_batch()
    steps = stock_horizon()
    source_total = source_counts()
    if source_total < steps * BATCH_TOKENS:
        raise RuntimeError(f"Pinned shards have {source_total:,} raw tokens for {steps * BATCH_TOKENS:,} training tokens")
    print(f"Using batch {batch}, {steps:,} updates, {steps * BATCH_TOKENS:,} packed tokens per full run, "
          f"{source_total:,} raw training tokens available", flush=True)

    a = complete_full(A, batch, steps)
    if a["progress"]["val_bpb"] >= float(progress_rows(A.tag)[0]["val_bpb"]):
        raise RuntimeError("Stock validation BPB did not improve from initialization")
    b = complete_full(B, batch, steps)
    c = complete_full(C, batch, steps)
    b2 = complete_full(B2, batch, steps)
    if c["progress"]["dead_expert_share"] >= 0.10:
        raise RuntimeError(f"Run C exceeded the dead-expert limit: {c['progress']['dead_expert_share']:.2%}")

    picks = screen(batch, steps // 4)
    confirmed = []
    for pick in picks:
        variant = C if (
            pick.hidden == C.hidden and pick.experts == C.experts and pick.density == C.density
            and pick.top_k == C.top_k and not pick.disjoint
        ) else pick
        result = complete_full(variant, batch, steps)
        confirmed.append({"screen_pick": pick.tag, "full_result": result})
    curve = complete_full(CURVE, batch, steps)

    bpb_noise = abs(b["bpb_val"] - b2["bpb_val"])
    core_noise = abs(b["core"] - b2["core"])
    gain = b["bpb_val"] - c["bpb_val"]
    gap = b["bpb_val"] - a["bpb_val"]
    gap_closed = gain / gap if gap != 0 else None
    learned_density = c["progress"]["density_mean"]
    candidate_health = {
        "finite_scores": all(math.isfinite(c[key]) for key in ("bpb_val", "core")),
        "dead_expert_share_below_10_percent": c["progress"]["dead_expert_share"] < 0.10,
        "hard_density_within_20_percent_of_target": abs(learned_density - C.density) <= 0.2 * C.density,
    }
    selected = min([c, *(row["full_result"] for row in confirmed)], key=lambda run: run["bpb_val"])
    report = {
        "nanochat_base": UPSTREAM,
        "experiment_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        "dataset_revision": DATASET_REVISION,
        "attention_window_pattern": "L", "source_training_tokens": source_total,
        "device_batch": batch, "sequence_length": SEQ_LEN, "batch_tokens": BATCH_TOKENS,
        "full_updates": steps, "full_training_tokens": steps * BATCH_TOKENS,
        "full_runs": [a, b, c, b2, curve], "screen_confirmations": confirmed,
        "stock_reference": "No directly comparable public d12 result established for this pinned data and all-global attention.",
        "bpb_noise": bpb_noise, "core_noise": core_noise, "gap_closed": gap_closed,
        "level_0_candidate_health": candidate_health,
        "level_1_experts_help": gain > 2 * bpb_noise,
        "level_2_half_gap_closed": gap > 0 and gap_closed >= 0.5,
        "level_3_within_stock_noise_on_bpb_and_core": (
            c["bpb_val"] <= a["bpb_val"] + bpb_noise and c["core"] >= a["core"] - core_noise
        ),
        "nominal_stock_to_C_mlp_ratio": a["mlp_weights_per_layer"] / c["mlp_weights_per_layer"],
        "measured_C_packing": packing_factor(c, [b, curve, a]),
        "retained_model": selected["tag"],
    }
    write_json(RESULTS / "final.json", report)
    write_report(report)
    for tag in {c["tag"], *(row["full_result"]["tag"] for row in confirmed)} - {selected["tag"]}:
        remove_checkpoint(tag)
    return report

def write_report(report):
    screening = read_json(RESULTS / "screening.json")
    runs = [*report["full_runs"]]
    for row in report["screen_confirmations"]:
        run = row["full_result"]
        if run["tag"] not in {result["tag"] for result in runs}:
            runs.append(run)
    lines = [
        "# Depth-12 gated MLP results", "",
        f"Each full run used {report['full_training_tokens']:,} packed tokens across "
        f"{report['full_updates']:,} updates. The primary score is held-out bits per byte "
        "from nanochat's final evaluation. All gated headline scores use hard masks.",
        "", "| Run | Held-out BPB | CORE | MLP entries per layer |",
        "| --- | ---: | ---: | ---: |",
    ]
    for run in runs:
        lines.append(f"| {run['tag']} | {run['bpb_val']:.6f} | {run['core']:.6f} | "
                     f"{run['mlp_weights_per_layer']:,} |")
    gap = report["gap_closed"]
    gap_text = f"{gap:.1%}" if gap is not None else "undefined because A and B tied"
    c = report["full_runs"][2]
    lines.extend([
        "", f"Seed-to-seed noise on B was {report['bpb_noise']:.6f} BPB and "
        f"{report['core_noise']:.6f} CORE. C closed {gap_text} of the dense BPB gap.",
        f"C's hard masks had {c['progress']['density_mean']:.1%} density and "
        f"{c['progress']['dead_expert_share']:.1%} rarely picked experts.",
        report["stock_reference"], "", "## Thresholds", "",
        f"- C beats B by more than twice the BPB noise: {report['level_1_experts_help']}.",
        f"- C closes at least half the A to B gap: {report['level_2_half_gap_closed']}.",
        "- C is within the measured noise of stock or better on BPB and CORE: "
        f"{report['level_3_within_stock_noise_on_bpb_and_core']}.",
    ])
    packing = report["measured_C_packing"]
    if "factor" in packing:
        packing_text = f"{packing['factor']:.3f}× by interpolation between the measured dense sizes"
    elif "lower_bound" in packing:
        packing_text = f"at least {packing['lower_bound']:.3f}× because C beat the largest dense model"
    elif "upper_bound" in packing:
        packing_text = f"below {packing['upper_bound']:.3f}× because C trailed the smallest dense model"
    else:
        packing_text = f"unresolved because {packing['status']}"
    lines.extend([
        "", f"The measured packing factor is {packing_text}. The nominal ratio of stock "
        f"to C's MLP entries is {report['nominal_stock_to_C_mlp_ratio']:.3f}×.",
        "", "## Screening", "",
        f"Short B noise was {screening['bpb_noise']:.6f} BPB. The best grid cell was "
        f"{screening['grid_by_bpb'][0]['tag']} at {screening['grid_by_bpb'][0]['bpb']:.6f} BPB.",
        "See [all short scores](screening.json) and [training progress](progress.png).",
        f"The retained weights are for {report['retained_model']}.",
    ])
    path = RESULTS / "report.md"
    temporary = path.with_suffix(".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-only", action="store_true", help="run the 200-step smoke test and capped CORE")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    os.environ["NANOCHAT_BASE_DIR"] = str(BASE)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "inductor"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / "triton"))
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    with (RESULTS / ".campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.smoke_only:
            prepare_inputs()
            result = run_smoke()
        else:
            result = campaign()
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
