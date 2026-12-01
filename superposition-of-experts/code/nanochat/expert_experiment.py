"""Progress measurements and resumable checkpoints for the single-GPU experiment."""

import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F

from nanochat.checkpoint_manager import save_checkpoint


PROGRESS_FIELDS = (
    "step", "tokens_seen", "hours", "train_loss", "val_bpb", "val_loss", "val_acc",
    "tok_per_sec", "tau", "density_mean", "density_by_expert", "overlap_mean",
    "neuron_load_min", "neuron_load_median", "neuron_load_max", "dead_expert_share",
    "active_share", "val_bpb_soft", "cropped_tokens",
)


def rewind_progress(path, step):
    if not path.exists():
        return False
    with path.open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if int(row["step"]) <= step]
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, PROGRESS_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)
    return bool(rows and int(rows[-1]["step"]) == step)


def append_progress(path, row):
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, PROGRESS_FIELDS)
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def publish_checkpoint(directory, step, model, optimizer, metadata):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory, prefix=".saving-") as staging:
        save_checkpoint(staging, step, model, optimizer, metadata)
        for name in (f"model_{step:06d}.pt", f"optim_{step:06d}_rank0.pt", f"meta_{step:06d}.json"):
            (Path(staging) / name).replace(directory / name)
    for old_meta in directory.glob("meta_*.json"):
        if old_meta.stem != f"meta_{step:06d}":
            old_step = old_meta.stem.removeprefix("meta_")
            old_meta.unlink()
            (directory / f"model_{old_step}.pt").unlink(missing_ok=True)
            (directory / f"optim_{old_step}_rank0.pt").unlink(missing_ok=True)


def set_temperature(mlps, step, iterations):
    tau = 1.0 - 0.9 * min(1.0, step / (0.6 * iterations))
    for mlp in mlps:
        mlp.tau.fill_(tau)
    return tau


@torch.inference_mode()
def measure_progress(model, build_loader, steps, token_bytes, mlps):
    device = model.get_device()
    for mlp in mlps:
        mlp.collect_routing = True
        mlp.route_counts = torch.zeros(mlp.router.out_features, dtype=torch.int64, device=device)
        mlp.active_count = torch.zeros((), dtype=torch.int64, device=device)

    def measure():
        totals = torch.zeros(5, dtype=torch.float64, device=device)
        for _, (inputs, targets) in zip(range(steps), build_loader()):
            targets = targets.flatten()
            logits = model(inputs).flatten(0, 1)
            loss = F.cross_entropy(logits, targets, reduction="none")
            nbytes = token_bytes[targets]
            totals += torch.stack((
                (loss * (nbytes > 0)).sum(dtype=torch.float64),
                nbytes.sum(),
                loss.sum(dtype=torch.float64),
                (logits.argmax(dim=-1) == targets).sum(),
                totals.new_tensor(targets.numel()),
            ))
        nats, byte_count, loss, correct, tokens = totals.tolist()
        return nats / (math.log(2) * byte_count), loss / tokens, correct / tokens, tokens

    try:
        bpb, loss, acc, tokens = measure()
    finally:
        for mlp in mlps:
            mlp.collect_routing = False
    measurements = dict(val_bpb=bpb, val_loss=loss, val_acc=acc)
    if not mlps:
        return measurements

    binary_masks = torch.stack([mlp.masks().float() for mlp in mlps])
    density = binary_masks.mean(dim=-1)
    intersection = binary_masks @ binary_masks.transpose(1, 2)
    sizes = binary_masks.sum(dim=-1)
    union = sizes.unsqueeze(2) + sizes.unsqueeze(1) - intersection
    expert_count = sizes.size(1)
    i, j = torch.triu_indices(expert_count, expert_count, offset=1, device=device)
    overlap = (intersection[:, i, j] / union[:, i, j].clamp_min(1)).mean() if i.numel() else density.new_zeros(())
    load = binary_masks.sum(dim=1).flatten()
    routes = torch.stack([mlp.route_counts for mlp in mlps])
    # "Almost never" means fewer than 1% of the assignments an evenly used expert gets.
    dead_share = (routes < (0.01 * tokens * mlps[0].k / expert_count)).float().mean()
    active_count = torch.stack([mlp.active_count for mlp in mlps]).sum()
    measurements.update(
        density_mean=density.mean().item(),
        density_by_expert=json.dumps(density.tolist(), separators=(",", ":")),
        overlap_mean=overlap.item(),
        neuron_load_min=int(load.min().item()),
        neuron_load_median=torch.quantile(load, 0.5).item(),
        neuron_load_max=int(load.max().item()),
        dead_expert_share=dead_share.item(),
        active_share=active_count.item() / (tokens * binary_masks.size(0) * binary_masks.size(2)),
    )
    if mlps[0].mask_scores is not None:
        try:
            for mlp in mlps:
                mlp.soft_eval = True
            measurements["val_bpb_soft"] = measure()[0]
        finally:
            for mlp in mlps:
                mlp.soft_eval = False
    return measurements
