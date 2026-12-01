"""Train the paired wide dense and superposition-of-experts language models."""

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanochat.wide_model import (
    ARM_CONFIGS,
    EXPERT_WIDTH,
    HIDDEN,
    WideBlock,
    make_wide_model,
    wide_model_config,
)


REPLAY = Path("/mnt/d/nanochat-experts/fineweb-followup/base/jan7_d12_replay.npy")
DEFAULT_ROOT = Path("/mnt/d/nanochat-experts/wide-results")
MAX_UPDATES = 16512
HISTORICAL_STEPS = 2064
LANES = 8
SEQUENCES = 32
LENGTH = 2048
MICROBATCH = 4
SAVE_EVERY = 512
SAVE_UPDATES = {8, 2064, 8256, 16512}
PEAK_LR = 3e-4
MIN_LR = 3e-5
WARMUP = 330


def configure_cuda_determinism():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def learning_rate(update):
    step = update + 1
    if step >= MAX_UPDATES:
        return MIN_LR
    if step <= WARMUP:
        return PEAK_LR * step / WARMUP
    progress = (step - WARMUP) / (MAX_UPDATES - WARMUP)
    return MIN_LR + 0.5 * (PEAK_LR - MIN_LR) * (1 + math.cos(math.pi * progress))


def replay_position(update):
    return divmod(update, LANES)


def _atomic_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, path)


def _rng_state(include_cuda=False):
    state = {"cpu": torch.get_rng_state()}
    if include_cuda:
        state["cuda"] = torch.cuda.get_rng_state()
    return state


def _restore_rng(state, restore_cuda=False):
    torch.set_rng_state(state["cpu"].cpu())
    if restore_cuda and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"].cpu())


def _checkpoint_config(arm, model):
    if hasattr(model, "checkpoint_config"):
        return model.checkpoint_config()
    try:
        return wide_model_config(arm).__dict__.copy()
    except ValueError:
        return {"variant": arm}


def save_checkpoint(path, arm, model, optimizer, update):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    step, lane = replay_position(update)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "update": update,
            "arm": arm,
            "config": _checkpoint_config(arm, model),
            "rng": _rng_state(any(parameter.is_cuda for parameter in model.parameters())),
            "replay_cursor": {"historical_step": step, "lane": lane},
        },
        temporary,
    )
    os.replace(temporary, path)


def load_checkpoint(path, arm, model, optimizer, device):
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload["arm"] != arm:
        raise ValueError(f"Checkpoint arm {payload['arm']!r} does not match {arm!r}")
    expected_config = _checkpoint_config(arm, model)
    if "config" in payload:
        if payload["config"] != expected_config:
            raise ValueError("Checkpoint model config does not match the requested arm")
    elif arm not in {"dense", "soe"}:
        raise ValueError(f"Checkpoint for {arm!r} lacks required model config")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    model.invalidate_mask_caches()
    restore_cuda = torch.device(device).type == "cuda"
    _restore_rng(payload["rng"], restore_cuda)
    step, lane = replay_position(payload["update"])
    if payload["replay_cursor"] != {"historical_step": step, "lane": lane}:
        raise ValueError("Checkpoint replay cursor does not match its completed update")
    return payload["update"]


def _model_digest(model, common_only=False):
    digests = {}
    for name, tensor in model.state_dict().items():
        if common_only and (".router." in name or name.endswith(".scores")):
            continue
        raw = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
        digests[name] = hashlib.sha256(raw).digest()
    return digests


def _tree_digest(value):
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str(tensor.dtype).encode())
            digest.update(str(tuple(tensor.shape)).encode())
            digest.update(tensor.reshape(-1).view(torch.uint8).numpy())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(repr(key).encode())
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            digest.update(type(item).__name__.encode())
            for child in item:
                visit(child)
        else:
            digest.update(repr(item).encode())

    visit(value)
    return digest.hexdigest()


def _gradient_digest(model):
    return _tree_digest({
        name: parameter.grad
        for name, parameter in model.named_parameters()
        if parameter.grad is not None
    })


def verify_initialization():
    dense = make_wide_model("dense")
    dense_digests = _model_digest(dense, common_only=True)
    dense_count = sum(parameter.numel() for parameter in dense.parameters())
    del dense
    masks = {}
    score_digest = None
    for arm in ("soe15", "soe", "static25", "soe35"):
        model = make_wide_model(arm)
        if _model_digest(model, common_only=True) != dense_digests:
            raise AssertionError(f"Dense and {arm} common initialization differs")
        count = sum(parameter.numel() for parameter in model.parameters())
        if dense_count != 130_036_224 or count != 131_707_392:
            raise AssertionError((arm, dense_count, count))
        block = model.blocks[0]
        masks[arm] = block.hard_masks().clone()
        current_score_digest = _tree_digest(block.scores)
        if score_digest is not None and current_score_digest != score_digest:
            raise AssertionError("Expert variants did not start from the same mask rankings")
        score_digest = current_score_digest
        if block.scores.requires_grad == model.static_masks:
            raise AssertionError(f"Unexpected mask-score gradient setting for {arm}")
        if not block.router.weight.requires_grad:
            raise AssertionError(f"Router is frozen for {arm}")
        del model
    for arm, width in (("soe15", 1229), ("soe", 2048), ("static25", 2048), ("soe35", 2867)):
        if not torch.equal(masks[arm].sum(dim=1), torch.full((16,), width)):
            raise AssertionError(f"Wrong seeded mask width for {arm}")
    if not torch.equal(masks["soe"], masks["static25"]):
        raise AssertionError("Static-25 does not share the learned-25 initial membership")
    if (masks["soe15"] & ~masks["soe"]).any() or (masks["soe"] & ~masks["soe35"]).any():
        raise AssertionError("Density variants are not nested initial rankings")


def verify_straight_through():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        block = WideBlock()
        block.enable_experts()
        x = torch.randn(1, 2, 512).to(torch.bfloat16)
        angles = torch.outer(
            torch.arange(2, dtype=torch.float32),
            10000 ** (-torch.arange(0, 64, 2, dtype=torch.float32) / 64),
        )
        cos, sin = angles.cos().to(torch.bfloat16), angles.sin().to(torch.bfloat16)
        block.train()
        training_output = block(x, cos, sin)
        training_output.float().square().mean().backward()
        for parameter in (block.router.weight, block.scores, block.up.weight, block.down.weight):
            if parameter.grad is None or not torch.isfinite(parameter.grad).all() or parameter.grad.norm() == 0:
                raise AssertionError("Straight-through gradient did not reach every required tensor")
        pairs = block.last_pairs.clone()
        block.eval()
        with torch.no_grad():
            hard_output = block(x, cos, sin, pairs)
        torch.testing.assert_close(training_output, hard_output, rtol=0, atol=0)

        tied_router = torch.zeros(1, 1, 16)
        if not torch.equal(block._top_two(tied_router), torch.tensor([[[0, 1]]])):
            raise AssertionError("Router ties do not prefer lower expert indices")
        with torch.no_grad():
            block.scores.zero_()
        block.invalidate_mask_cache()
        masks = block.hard_masks()
        expected = torch.zeros(HIDDEN, dtype=torch.bool)
        expected[:EXPERT_WIDTH] = True
        if not torch.equal(masks[0], expected):
            raise AssertionError("Mask ties do not prefer lower neuron indices")
        if (masks[0] | masks[1]).sum().item() != EXPERT_WIDTH:
            raise AssertionError("Overlapping expert neurons were counted more than once")

        before = masks.clone()
        optimizer = torch.optim.AdamW([block.scores], lr=0.1, fused=True)
        block.scores.grad = -torch.ones_like(block.scores)
        block.scores.grad[:, :EXPERT_WIDTH].fill_(1)
        optimizer.step()
        block.invalidate_mask_cache()
        if torch.equal(before, block.hard_masks()):
            raise AssertionError("Mask cache did not refresh after a fused AdamW step")

        hard = torch.ones((), dtype=torch.bfloat16)
        soft = torch.tensor(0.3, dtype=torch.bfloat16)
        if hard + (soft - soft.detach()) != hard:
            raise AssertionError("Straight-through grouping changed the hard forward value")

        with torch.no_grad():
            torch.manual_seed(172)
            nn.init.normal_(block.scores, std=0.1)
        block.invalidate_mask_cache()
        block.scores.requires_grad_(False)
        block.train()
        for parameter in (block.router.weight, block.scores, block.up.weight, block.down.weight):
            parameter.grad = None
        frozen_masks = block.hard_masks().clone()
        static_output = block(x, cos, sin)
        static_output.float().square().mean().backward()
        for name, parameter in (
            ("router", block.router.weight),
            ("up", block.up.weight),
            ("down", block.down.weight),
        ):
            if parameter.grad is None or parameter.grad.norm() == 0:
                raise AssertionError(f"Static-mask training did not reach {name}")
        if block.scores.grad is not None or not torch.equal(block.hard_masks(), frozen_masks):
            raise AssertionError("Static-mask membership changed during backward")


class _TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(32768, 4)

    def forward(self, ids):
        hidden = self.emb(ids)
        return F.linear(hidden, self.emb.weight)

    def invalidate_mask_caches(self):
        pass


def _tiny_update(model, optimizer, replay, update):
    step, lane = replay_position(update)
    tokens = torch.from_numpy(replay[lane, step, :33].astype(np.int64))
    optimizer.param_groups[0]["lr"] = learning_rate(update)
    optimizer.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(tokens[:-1]), tokens[1:])
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if not torch.isfinite(loss) or not torch.isfinite(norm):
        raise AssertionError("Non-finite verification update")
    optimizer.step()
    return step, lane


def verify_resume():
    replay = np.load(REPLAY, mmap_mode="r")
    if replay.shape != (LANES, HISTORICAL_STEPS, SEQUENCES * LENGTH + 1) or replay.dtype != np.uint16:
        raise AssertionError("Replay shape or dtype differs from the training contract")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(99)
        initial = _TinyLM().state_dict()

        uninterrupted = _TinyLM()
        uninterrupted.load_state_dict(initial)
        uninterrupted_optimizer = torch.optim.AdamW(
            uninterrupted.parameters(), lr=PEAK_LR, betas=(0.9, 0.95), weight_decay=0.01,
        )
        _tiny_update(uninterrupted, uninterrupted_optimizer, replay, 7)
        uninterrupted_position = _tiny_update(uninterrupted, uninterrupted_optimizer, replay, 8)

        resumed = _TinyLM()
        resumed.load_state_dict(initial)
        resumed_optimizer = torch.optim.AdamW(
            resumed.parameters(), lr=PEAK_LR, betas=(0.9, 0.95), weight_decay=0.01,
        )
        _tiny_update(resumed, resumed_optimizer, replay, 7)
        saved_optimizer_digest = _tree_digest(resumed_optimizer.state_dict())
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "resume.pt"
            save_checkpoint(checkpoint, "verify", resumed, resumed_optimizer, 8)
            reloaded = _TinyLM()
            reloaded_optimizer = torch.optim.AdamW(
                reloaded.parameters(), lr=PEAK_LR, betas=(0.9, 0.95), weight_decay=0.01,
            )
            completed = load_checkpoint(checkpoint, "verify", reloaded, reloaded_optimizer, "cpu")
            if completed != 8:
                raise AssertionError(completed)
            if _tree_digest(reloaded_optimizer.state_dict()) != saved_optimizer_digest:
                raise AssertionError("Optimizer state changed across CPU checkpoint reload")
            resumed_position = _tiny_update(reloaded, reloaded_optimizer, replay, completed)

            legacy_checkpoint = Path(directory) / "legacy.pt"
            legacy = torch.load(checkpoint, map_location="cpu", weights_only=False)
            legacy.pop("config")
            legacy["arm"] = "dense"
            torch.save(legacy, legacy_checkpoint)
            legacy_model = _TinyLM()
            legacy_optimizer = torch.optim.AdamW(
                legacy_model.parameters(), lr=PEAK_LR, betas=(0.9, 0.95), weight_decay=0.01,
            )
            if load_checkpoint(
                legacy_checkpoint, "dense", legacy_model, legacy_optimizer, "cpu",
            ) != 8:
                raise AssertionError("Legacy dense checkpoint did not restore")
            for expected, actual in zip(resumed.parameters(), legacy_model.parameters()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        if uninterrupted_position != resumed_position or resumed_position != (1, 0):
            raise AssertionError((uninterrupted_position, resumed_position))
        for expected, actual in zip(uninterrupted.parameters(), reloaded.parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def verify():
    started = time.perf_counter()
    verify_initialization()
    verify_straight_through()
    verify_resume()
    print(json.dumps({"verified": True, "seconds": time.perf_counter() - started}), flush=True)


def make_optimizer(model, fused):
    return torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=PEAK_LR,
        betas=(0.9, 0.95),
        weight_decay=0.01,
        fused=fused,
    )


def production_update(model, optimizer, replay, update, device, microbatch=MICROBATCH, trace=False):
    if microbatch < 1 or SEQUENCES % microbatch:
        raise ValueError(f"--microbatch must be a positive divisor of {SEQUENCES}")
    accumulations = SEQUENCES // microbatch
    historical_step, lane = replay_position(update % MAX_UPDATES)
    tokens = torch.from_numpy(replay[lane, historical_step].astype(np.int64)).to(device)
    inputs = tokens[:-1].view(SEQUENCES, LENGTH)
    targets = tokens[1:].view(SEQUENCES, LENGTH)
    lr = learning_rate(update)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    loss_value = 0.0
    for first in range(0, SEQUENCES, microbatch):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs[first:first + microbatch])
            loss = F.cross_entropy(
                logits.flatten(0, 1), targets[first:first + microbatch].reshape(-1),
            )
        (loss / accumulations).backward()
        loss_value += loss.detach().float().item() / accumulations
        del logits, loss
    grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if not math.isfinite(loss_value):
        raise FloatingPointError(f"Non-finite loss at completed update {update + 1}")
    gradient_digest = _gradient_digest(model) if trace else None
    optimizer.step()
    model.invalidate_mask_caches()
    torch.cuda.synchronize()
    metrics = {
        "historical_step": historical_step,
        "lane": lane,
        "loss": loss_value,
        "learning_rate": lr,
        "gradient_norm": float(grad_norm),
        "step_seconds": time.perf_counter() - started,
    }
    if gradient_digest is not None:
        metrics["gradient_digest"] = gradient_digest
    return metrics


def verify_cuda(arm, replay_path=REPLAY, microbatch=MICROBATCH):
    configure_cuda_determinism()
    if not torch.cuda.is_available():
        raise RuntimeError("--verify-cuda requires CUDA")
    device = torch.device("cuda")
    replay = np.load(replay_path, mmap_mode="r")
    model = make_wide_model(arm).to(device).train()
    optimizer = make_optimizer(model, fused=True)
    first = production_update(model, optimizer, replay, 7, device, microbatch)
    if (first["historical_step"], first["lane"]) != (0, 7):
        raise AssertionError(first)
    with tempfile.TemporaryDirectory(prefix="wide-verify-", dir="/mnt/d/nanochat-experts") as directory:
        checkpoint = Path(directory) / f"{arm}.pt"
        checkpoint_model_digest = _model_digest(model)
        checkpoint_optimizer_digest = _tree_digest(optimizer.state_dict())
        save_checkpoint(checkpoint, arm, model, optimizer, 8)
        uninterrupted = production_update(
            model, optimizer, replay, 8, device, microbatch, trace=True,
        )
        uninterrupted_state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }
        del model, optimizer
        gc.collect()
        torch.cuda.empty_cache()

        resumed_model = make_wide_model(arm).to(device).train()
        resumed_optimizer = make_optimizer(resumed_model, fused=True)
        completed = load_checkpoint(
            checkpoint, arm, resumed_model, resumed_optimizer, device,
        )
        if completed != 8:
            raise AssertionError(completed)
        if _model_digest(resumed_model) != checkpoint_model_digest:
            raise AssertionError("Model state changed across checkpoint reload")
        if _tree_digest(resumed_optimizer.state_dict()) != checkpoint_optimizer_digest:
            raise AssertionError("Optimizer state changed across checkpoint reload")
        resumed = production_update(
            resumed_model, resumed_optimizer, replay, completed, device, microbatch, trace=True,
        )
        mismatches = []
        for name, actual in resumed_model.state_dict().items():
            expected = uninterrupted_state[name]
            actual = actual.detach().cpu()
            if not torch.equal(actual, expected):
                difference = (actual.float() - expected.float()).abs()
                mismatches.append({
                    "name": name,
                    "different": int((actual != expected).sum()),
                    "max_abs": float(difference.max()),
                })
    if (uninterrupted["historical_step"], uninterrupted["lane"]) != (1, 0):
        raise AssertionError(uninterrupted)
    if (resumed["historical_step"], resumed["lane"]) != (1, 0):
        raise AssertionError(resumed)
    if mismatches:
        raise AssertionError(f"Full-width weights differ after atomic resume: {mismatches[:8]}")
    for key in ("loss", "learning_rate", "gradient_norm", "gradient_digest"):
        if resumed[key] != uninterrupted[key]:
            raise AssertionError((key, resumed[key], uninterrupted[key]))
    print(
        json.dumps({
            "verified_cuda": True,
            "arm": arm,
            "resume_update": completed,
            "historical_step": resumed["historical_step"],
            "lane": resumed["lane"],
            "step_seconds": {
                "before_checkpoint": first["step_seconds"],
                "uninterrupted": uninterrupted["step_seconds"],
                "resumed": resumed["step_seconds"],
            },
        }),
        flush=True,
    )


def train(
    arm,
    until,
    root,
    replay_path=REPLAY,
    microbatch=MICROBATCH,
    save_every=SAVE_EVERY,
    stop_file=None,
    *,
    repeat_replay=False,
):
    configure_cuda_determinism()
    if not torch.cuda.is_available():
        raise RuntimeError("Wide training requires CUDA")
    if until < 0 or (until > MAX_UPDATES and not repeat_replay):
        raise ValueError(f"--until must be between 0 and {MAX_UPDATES} for a single replay")
    if microbatch < 1 or SEQUENCES % microbatch:
        raise ValueError(f"--microbatch must be a positive divisor of {SEQUENCES}")
    if save_every < 1:
        raise ValueError("--save-every must be positive")
    root.mkdir(parents=True, exist_ok=True)
    checkpoint_path = root / f"{arm}.pt"
    checkpoint_path.with_suffix(".pt.tmp").unlink(missing_ok=True)
    progress_path = root / f"{arm}.json"
    device = torch.device("cuda")
    model = make_wide_model(arm).to(device)
    optimizer = make_optimizer(model, fused=True)
    update = load_checkpoint(checkpoint_path, arm, model, optimizer, device) if checkpoint_path.exists() else 0
    if update > until:
        raise ValueError(f"Checkpoint is already at update {update}, beyond requested {until}")

    replay = np.load(replay_path, mmap_mode="r")
    expected_shape = (LANES, HISTORICAL_STEPS, SEQUENCES * LENGTH + 1)
    if replay.shape != expected_shape or replay.dtype != np.uint16:
        raise ValueError(f"Unexpected replay {replay.shape}, {replay.dtype}")

    model.train()
    checkpoint_update = update
    run_started = time.perf_counter()
    latest = None
    try:
        while update < until:
            metrics = production_update(model, optimizer, replay, update, device, microbatch)
            update += 1
            stop_requested = stop_file is not None and stop_file.exists()
            if update % save_every == 0 or update in SAVE_UPDATES or update == until or stop_requested:
                save_checkpoint(checkpoint_path, arm, model, optimizer, update)
                checkpoint_update = update
            latest = {
                "arm": arm,
                "config": model.checkpoint_config(),
                "update": update,
                "until": until,
                "checkpoint_update": checkpoint_update,
                "microbatch": microbatch,
                "save_every": save_every,
                "replay": str(replay_path),
                **metrics,
                "targets_per_second": SEQUENCES * LENGTH / metrics["step_seconds"],
                "run_seconds": time.perf_counter() - run_started,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
                "device": torch.cuda.get_device_name(),
                "complete": update == until,
                "stopped": stop_requested and update < until,
            }
            _atomic_json(progress_path, latest)
            print(json.dumps(latest), flush=True)
            if stop_requested:
                break
    except KeyboardInterrupt:
        if latest is not None:
            latest.update({"checkpoint_update": checkpoint_update, "complete": False, "interrupted": True})
            _atomic_json(progress_path, latest)
        raise

    if update == until and latest is None:
        latest = {
            "arm": arm,
            "config": model.checkpoint_config(),
            "update": update,
            "until": until,
            "checkpoint_update": update,
            "complete": True,
            "stopped": False,
            "device": torch.cuda.get_device_name(),
        }
        _atomic_json(progress_path, latest)
        print(json.dumps(latest), flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=tuple(ARM_CONFIGS))
    parser.add_argument("--until", type=int)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--replay", type=Path, default=REPLAY)
    parser.add_argument("--microbatch", type=int, default=MICROBATCH)
    parser.add_argument("--save-every", type=int, default=SAVE_EVERY)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--verify-cuda", action="store_true")
    args = parser.parse_args(argv)
    if args.microbatch < 1 or SEQUENCES % args.microbatch:
        parser.error(f"--microbatch must be a positive divisor of {SEQUENCES}")
    if args.save_every < 1:
        parser.error("--save-every must be positive")
    if args.verify and args.verify_cuda:
        parser.error("choose one verification mode")
    if args.verify:
        if args.arm is not None or args.until is not None:
            parser.error("--verify does not accept --arm or --until")
    elif args.verify_cuda:
        if args.until is not None:
            parser.error("--verify-cuda does not accept --until")
        args.arm = args.arm or "dense"
    elif args.arm is None or args.until is None:
        parser.error("training requires --arm and --until")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.verify:
        verify()
    elif arguments.verify_cuda:
        verify_cuda(arguments.arm, arguments.replay, arguments.microbatch)
    else:
        train(
            arguments.arm,
            arguments.until,
            arguments.root,
            arguments.replay,
            arguments.microbatch,
            arguments.save_every,
            arguments.stop_file,
        )
