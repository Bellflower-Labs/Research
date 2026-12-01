"""Pack and replay the January nanochat depth-12 training stream."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import chain
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from nanochat.common import get_base_dir
from nanochat.tokenizer import get_tokenizer


STEPS = 2064
LANES = 8
SEQUENCES_PER_LANE = 32
SEQUENCE_LENGTH = 2048
LANE_TOKENS = SEQUENCES_PER_LANE * SEQUENCE_LENGTH
BATCH_TOKENS = LANES * LANE_TOKENS
DATASET_REVISION = "4c8f30d6756da75362432a4d5569e1b229263b71"
RECIPE_REVISION = "ccf4b7f9bf91a250aa398a0cecab270bcea56050"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pack_lane(rank, shards, temporary):
    tokenizer = get_tokenizer()
    assert tokenizer.get_vocab_size() == 32768
    bos = tokenizer.get_bos_token_id()
    out = np.load(temporary, mmap_mode="r+")[rank].reshape(-1)
    cursor = 0
    for shard in shards:
        parquet = pq.ParquetFile(shard)
        for group in range(rank, parquet.num_row_groups, LANES):
            texts = parquet.read_row_group(group, columns=["text"]).column(0).to_pylist()
            for start in range(0, len(texts), 128):
                docs = tokenizer.encode(texts[start:start + 128], prepend=bos, num_threads=3)
                tokens = np.fromiter(chain.from_iterable(docs), dtype=np.uint16)
                n = min(len(tokens), out.size - cursor)
                out[cursor:cursor + n] = tokens[:n]
                cursor += n
                if cursor == out.size:
                    out.flush()
                    return {"rank": rank, "last_shard": shard.name, "last_row_group": group}
    raise RuntimeError(f"FineWeb-Edu lane {rank} ran out of source tokens at {cursor:,}")


def prepare(root, reference=None):
    shards = sorted((root / "base_data").glob("*.parquet"))
    if reference is None:
        expected = [f"shard_{i:05d}.parquet" for i in range(240)]
    else:
        last = max(endpoint["last_shard"] for endpoint in reference["lane_endpoints"])
        last_index = int(Path(last).stem.removeprefix("shard_"))
        expected = [f"shard_{i:05d}.parquet" for i in range(last_index + 1)]
        expected.append(reference["held_out_shard"])
    if [path.name for path in shards] != expected:
        raise ValueError("FineWeb-Edu shard list does not match the replay inputs")
    replay = root / "jan7_d12_replay.npy"
    manifest = replay.with_suffix(".json")
    if replay.exists() and manifest.exists():
        info = json.loads(manifest.read_text())
        if info["replay_sha256"] != sha256(replay) or (reference is not None and info != reference):
            raise ValueError("FineWeb replay differs from the prepared stream")
        return
    temporary = replay.with_suffix(".tmp")
    array = np.lib.format.open_memmap(
        temporary, mode="w+", dtype=np.uint16, shape=(LANES, STEPS, LANE_TOKENS + 1),
    )
    del array
    with ProcessPoolExecutor(max_workers=LANES) as pool:
        jobs = [pool.submit(pack_lane, rank, shards[:-1], temporary) for rank in range(LANES)]
        lane_endpoints = [job.result() for job in jobs]
    info = {
        "dataset": "karpathy/fineweb-edu-100b-shuffle",
        "dataset_revision": DATASET_REVISION,
        "recipe_revision": RECIPE_REVISION,
        "held_out_shard": shards[-1].name,
        "steps": STEPS,
        "tokens_per_step": BATCH_TOKENS,
        "target_tokens": STEPS * BATCH_TOKENS,
        "tokenizer_sha256": sha256(root / "tokenizer" / "tokenizer.pkl"),
        "replay_sha256": sha256(temporary),
        "lane_endpoints": lane_endpoints,
    }
    if reference is not None and info != reference:
        temporary.unlink()
        raise ValueError("Rebuilt FineWeb replay differs from the archived stream")
    temporary.replace(replay)
    info_tmp = manifest.with_suffix(".tmp")
    info_tmp.write_text(json.dumps(info, indent=2) + "\n")
    info_tmp.replace(manifest)
    print(json.dumps(info, indent=2), flush=True)


def replay_batches(path, batch_size, device, start_step=0, end_step=None):
    tokens = np.load(path, mmap_mode="r")
    if tokens.dtype != np.uint16 or tokens.shape != (LANES, STEPS, LANE_TOKENS + 1):
        raise ValueError(f"Unexpected FineWeb replay array {tokens.shape}, {tokens.dtype}")
    if SEQUENCES_PER_LANE % batch_size:
        raise ValueError("Replay microbatch size must divide the historical 32 sequences per lane")
    for step in range(start_step, STEPS if end_step is None else end_step):
        lanes = torch.from_numpy(tokens[:, step % STEPS, :].astype(np.int64)).to(device)
        state = {"replay_update": step}
        for lane in lanes:
            x = lane[:-1].view(SEQUENCES_PER_LANE, SEQUENCE_LENGTH)
            y = lane[1:].view(SEQUENCES_PER_LANE, SEQUENCE_LENGTH)
            for first in range(0, SEQUENCES_PER_LANE, batch_size):
                yield x[first:first + batch_size], y[first:first + batch_size], state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare"])
    parser.add_argument("--reference", type=Path, help="archived manifest for an exact replay rebuild")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text()) if args.reference else None
    prepare(Path(get_base_dir()), reference)
