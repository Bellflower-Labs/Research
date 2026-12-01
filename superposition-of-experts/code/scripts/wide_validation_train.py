"""Train two full replays and continue by tenths while development loss improves."""

import argparse
import gc
from itertools import count
import json
import os
from pathlib import Path
from statistics import mean
import time

import torch

from nanochat.wide_decode import CUDAGraphDecode, SparseDecoder
from scripts import wide_quality, wide_speed, wide_train


PASS_UPDATES = wide_train.MAX_UPDATES
MATCHED_DEV_UPDATES = (2_064, 8_256)


def validation_updates():
    yield from MATCHED_DEV_UPDATES
    yield PASS_UPDATES
    yield 2 * PASS_UPDATES
    for chunk in count(1):
        yield 2 * PASS_UPDATES + (chunk * PASS_UPDATES + 9) // 10


def retain_checkpoint(checkpoint, directory):
    directory.mkdir(exist_ok=True)
    selected = directory / checkpoint.name
    temporary = selected.with_suffix(".next")
    temporary.unlink(missing_ok=True)
    os.link(checkpoint, temporary)
    os.replace(temporary, selected)


def score(root, data_root, arm, update, split, output_root):
    gc.collect()
    torch.cuda.empty_cache()
    output = output_root / f"quality-{arm}-u{update:06d}-{split}.json"
    args = wide_quality.parse_args([
        "--root", str(root), "--data-root", str(data_root),
        "--arm", arm, "--split", split, str(output),
    ])
    wide_quality.evaluate(args)
    return output, json.loads(output.read_text())


def benchmark_decode(root, data_root, arm, update, output):
    if output.exists():
        receipt = json.loads(output.read_text())
        if (receipt["arm"], receipt["checkpoint_update"]) == (arm, update):
            return
        raise ValueError(f"Existing decode benchmark belongs to another checkpoint: {output}")
    gc.collect()
    torch.cuda.empty_cache()
    model, loaded_update, _ = wide_quality._load_checkpoint(root, arm, "cuda")
    if loaded_update != update:
        raise ValueError(f"Expected decode checkpoint {update}, found {loaded_update}")
    streams, data = wide_speed.load_streams(data_root, per_context=16, decode_tokens=128)
    timings = {}
    for context, documents in streams.items():
        decoder = SparseDecoder(model, sparse=False, max_seq_len=context + 128)
        runner = CUDAGraphDecode(decoder, context + 128)
        rows = []
        for document in documents:
            repeats = [wide_speed.run_request(runner, document, context) for _ in range(2)]
            rows.append({
                key: mean(repeat[key] for repeat in repeats)
                for key in ("prefill_ms", "decode_ms_per_token")
            })
        timings[str(context)] = {
            "documents": len(rows),
            "summary": wide_speed.summarize_backend(rows, 127),
        }
        del runner, decoder
        torch.cuda.empty_cache()
    wide_train._atomic_json(output, {
        "status": "complete",
        "arm": arm,
        "checkpoint_update": update,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "forced_tokens_per_document": 128,
        "repeats_per_document": 2,
        "data": data,
        "contexts": timings,
    })


def run(root, data_root, arm, microbatch):
    checkpoint = root / f"{arm}.pt"
    progress_path = root / "validation-progress.json"
    state = json.loads(progress_path.read_text()) if progress_path.exists() else {
        "arm": arm,
        "source_update": wide_quality._read_checkpoint_update(checkpoint),
        "started_unix": time.time(),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "microbatch": microbatch,
        "validations": [],
        "best_update": None,
        "best_dev_nll": None,
    }
    if state.get("phase") == "complete":
        return
    validations = state["validations"]
    seen = {row["update"] for row in validations}
    replay = data_root / "fineweb-followup/base/jan7_d12_replay.npy"
    stop_file = root / "stop"

    if not state.get("stop_update"):
        for target in validation_updates():
            if target in seen or target < state["source_update"]:
                continue
            if stop_file.exists():
                state.update(phase="paused")
                wide_train._atomic_json(progress_path, state)
                return
            state.update(phase="training", target_update=target)
            wide_train._atomic_json(progress_path, state)
            wide_train.train(
                arm, target, root, replay, microbatch=microbatch,
                stop_file=stop_file, repeat_replay=True,
            )
            if stop_file.exists():
                state.update(phase="paused")
                wide_train._atomic_json(progress_path, state)
                return
            if target in (PASS_UPDATES, 2 * PASS_UPDATES):
                retain_checkpoint(checkpoint, root / f"pass-{target // PASS_UPDATES}")
            state.update(phase="validation")
            wide_train._atomic_json(progress_path, state)
            output, quality = score(root, data_root, arm, target, "dev", root)
            loss = quality["text"]["mean_nll"]
            previous = validations[-1]["mean_nll"] if validations else None
            if state["best_dev_nll"] is None or loss < state["best_dev_nll"]:
                retain_checkpoint(checkpoint, root / "best")
                state.update(best_update=target, best_dev_nll=loss)
            validations.append({
                "update": target,
                "mean_nll": loss,
                "scored_targets": quality["text"]["scored_targets"],
            })
            if target > 2 * PASS_UPDATES and loss > previous:
                state.update(stop_update=target, stop_reason="development_loss_increased")
            wide_train._atomic_json(progress_path, state)
            if target not in MATCHED_DEV_UPDATES:
                output.unlink()
            if state.get("stop_update"):
                break

    checkpoints = {
        PASS_UPDATES: root / "pass-1",
        2 * PASS_UPDATES: root / "pass-2",
    }
    best = state["best_update"]
    state.update(phase="benchmarking", benchmark_updates=list(dict.fromkeys((*checkpoints, best))))
    wide_train._atomic_json(progress_path, state)
    for update in state["benchmark_updates"]:
        score(checkpoints.get(update, root / "best"), data_root, arm, update, "final", root)
    benchmark_decode(checkpoints.get(best, root / "best"), data_root, arm, best, root / "speed-h100.json")

    checkpoint.unlink(missing_ok=True)
    if best in checkpoints:
        (root / "best" / checkpoint.name).unlink(missing_ok=True)
    state.update(phase="complete", finished_unix=time.time())
    wide_train._atomic_json(progress_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(wide_train.ARM_CONFIGS), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--microbatch", type=int, required=True)
    args = parser.parse_args()
    run(args.root.resolve(), args.data_root.resolve(), args.arm, args.microbatch)


if __name__ == "__main__":
    main()
