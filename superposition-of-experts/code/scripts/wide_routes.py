"""Measure SoE routing and its cross-document reassignment diagnostic."""

import argparse
import json
import random
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nanochat.wide_model import ARM_CONFIGS, make_wide_model

LAYERS = 12
EXPERTS = 16
WIDTH = 8192
FINAL_UPDATE = 16512
LOGIT_CHUNK = 512


def model_masks(model):
    return torch.stack([block.hard_masks() for block in model.blocks_at_depth()])


def pair_codes(pairs):
    return pairs[..., 0].to(torch.int64) * EXPERTS + pairs[..., 1].to(torch.int64)


def width_summary(total, count, minimum, maximum):
    return {
        "mean": total / count,
        "minimum": int(minimum),
        "maximum": int(maximum),
    }


class RoutingStats:
    def __init__(self, masks):
        self.masks = masks
        self.tokens = torch.zeros(LAYERS, dtype=torch.int64)
        self.expert_traffic = torch.zeros(LAYERS, EXPERTS, dtype=torch.int64)
        self.pair_traffic = torch.zeros(LAYERS, EXPERTS * EXPERTS, dtype=torch.int64)
        self.width_tables = []
        self.union_masks = []
        self.device_unions = [None] * LAYERS
        self.eligible_total = torch.zeros(LAYERS, dtype=torch.int64)
        self.positive_total = torch.zeros(LAYERS, dtype=torch.int64)
        self.eligible_min = torch.full((LAYERS,), WIDTH, dtype=torch.int64)
        self.eligible_max = torch.zeros(LAYERS, dtype=torch.int64)
        self.positive_min = torch.full((LAYERS,), WIDTH, dtype=torch.int64)
        self.positive_max = torch.zeros(LAYERS, dtype=torch.int64)
        for layer in range(LAYERS):
            pairs = torch.arange(EXPERTS * EXPERTS)
            left, right = torch.div(pairs, EXPERTS, rounding_mode="floor"), pairs % EXPERTS
            unions = masks[layer][left] | masks[layer][right]
            self.union_masks.append(unions.cpu())
            self.width_tables.append(unions.sum(dim=-1, dtype=torch.int64).cpu())

    def add(self, pairs, up_outputs):
        for layer, (layer_pairs, up) in enumerate(zip(pairs, up_outputs)):
            flat_pairs = layer_pairs.reshape(-1, 2)
            codes = pair_codes(flat_pairs)
            if self.device_unions[layer] is None or self.device_unions[layer].device != up.device:
                self.device_unions[layer] = self.union_masks[layer].to(up.device)
            eligible = self.device_unions[layer][codes]
            positive = eligible & (up.reshape(-1, WIDTH) > 0)
            eligible_width = self.width_tables[layer][codes.cpu()]
            positive_width = positive.sum(dim=-1, dtype=torch.int64).cpu()
            self.tokens[layer] += len(flat_pairs)
            self.expert_traffic[layer] += torch.bincount(
                flat_pairs.flatten(), minlength=EXPERTS
            ).cpu()
            self.pair_traffic[layer] += torch.bincount(
                codes, minlength=EXPERTS * EXPERTS
            ).cpu()
            self.eligible_total[layer] += eligible_width.sum()
            self.positive_total[layer] += positive_width.sum()
            self.eligible_min[layer] = torch.minimum(self.eligible_min[layer], eligible_width.min())
            self.eligible_max[layer] = torch.maximum(self.eligible_max[layer], eligible_width.max())
            self.positive_min[layer] = torch.minimum(self.positive_min[layer], positive_width.min())
            self.positive_max[layer] = torch.maximum(self.positive_max[layer], positive_width.max())

    def report(self, initial, initial_masks, model):
        masks = self.masks.cpu()
        initial_masks = initial_masks.cpu()
        layers = []
        initial_blocks = initial.blocks_at_depth()
        for layer, block in enumerate(model.blocks_at_depth()):
            counts = self.pair_traffic[layer].reshape(EXPERTS, EXPERTS)
            i, j = torch.triu_indices(EXPERTS, EXPERTS, offset=1)
            pair_overlap = (masks[layer, i] & masks[layer, j]).sum(dim=-1)
            pair_union = (masks[layer, i] | masks[layer, j]).sum(dim=-1)
            changed = masks[layer] ^ initial_masks[layer]
            initial_block = initial_blocks[layer]
            channel_traffic = self.pair_traffic[layer].to(torch.int64) @ self.union_masks[layer].to(torch.int64)
            layers.append({
                "tokens": int(self.tokens[layer]),
                "expert_traffic": self.expert_traffic[layer].tolist(),
                "nonzero_pairs": int((counts > 0).sum()),
                "pair_traffic": counts.tolist(),
                "pair_overlap_channels": {
                    "mean": pair_overlap.float().mean().item(),
                    "minimum": int(pair_overlap.min()),
                    "maximum": int(pair_overlap.max()),
                },
                "pair_jaccard": {
                    "mean": (pair_overlap / pair_union).float().mean().item(),
                    "minimum": (pair_overlap / pair_union).float().min().item(),
                    "maximum": (pair_overlap / pair_union).float().max().item(),
                },
                "mask_membership_changes_from_initial": changed.sum(dim=-1).tolist(),
                "mask_score_l2_change_from_initial": (block.scores.detach().cpu() - initial_block.scores).square().sum().sqrt().item(),
                "router_l2_change_from_initial": (block.router.weight.detach().cpu() - initial_block.router.weight).square().sum().sqrt().item(),
                "eligible_width": width_summary(
                    self.eligible_total[layer].item(), self.tokens[layer].item(),
                    self.eligible_min[layer].item(), self.eligible_max[layer].item(),
                ),
                "post_relu_positive_width": width_summary(
                    self.positive_total[layer].item(), self.tokens[layer].item(),
                    self.positive_min[layer].item(), self.positive_max[layer].item(),
                ),
                "traffic_weighted_eligible_width": self.eligible_total[layer].item() / self.tokens[layer].item(),
                "unused_channels": int((channel_traffic == 0).sum()),
                "channel_traffic": channel_traffic.tolist(),
            })
        return layers


@contextmanager
def capture_up_outputs(model):
    outputs = []

    def save(_, __, output):
        outputs.append(output.detach())

    hooks = [block.up.register_forward_hook(save) for block in model.blocks]
    try:
        yield outputs
    finally:
        for hook in hooks:
            hook.remove()


@dataclass
class RouteDocument:
    tokens: list[int]
    pairs: np.ndarray
    donors: np.ndarray | None = None


def group_tokens(group):
    return list(group.tokens)


def group_blocks(tokens):
    from scripts.wide_quality import iter_group_blocks
    yield from iter_group_blocks(tokens, block_size=2048)


def block_parts(block):
    offset, inputs, targets = block
    return inputs, targets, offset


def nll_from_hidden(model, hidden, targets):
    total = 0.0
    for start in range(0, hidden.shape[1], LOGIT_CHUNK):
        stop = min(start + LOGIT_CHUNK, hidden.shape[1])
        logits = model.logits_from_hidden(hidden[:, start:stop])
        total += F.cross_entropy(
            logits.flatten(0, 1).float(), targets[:, start:stop].flatten(), reduction="sum"
        ).double().item()
    return total


def natural_routes(model, groups, device, masks, score_nll=False):
    documents = []
    stats = RoutingStats(masks)
    total_nll = 0.0
    targets_seen = 0
    model.eval()
    with torch.inference_mode(), capture_up_outputs(model) as ups:
        for group in groups:
            tokens = group_tokens(group)
            route_blocks = []
            for inputs, targets, _ in map(block_parts, group_blocks(tokens)):
                ids = torch.as_tensor(inputs, dtype=torch.long, device=device).unsqueeze(0)
                ups.clear()
                hidden = model.hidden(ids)
                pairs = model.last_pairs.detach()
                if pairs.shape != (LAYERS, 1, len(inputs), 2):
                    raise RuntimeError(f"unexpected route shape {tuple(pairs.shape)}")
                stats.add(pairs, ups)
                route_blocks.append(pairs[:, 0].to("cpu", dtype=torch.uint8).numpy().copy())
                if score_nll:
                    target_tensor = torch.as_tensor(targets, dtype=torch.long, device=device).unsqueeze(0)
                    total_nll += nll_from_hidden(model, hidden, target_tensor)
                    targets_seen += target_tensor.numel()
            pairs = np.concatenate(route_blocks, axis=1) if route_blocks else np.empty((LAYERS, 0, 2), dtype=np.uint8)
            documents.append(RouteDocument(tokens, pairs))
    score = None if not score_nll else {
        "total_nll": total_nll,
        "nll": total_nll / targets_seen,
        "targets": targets_seen,
    }
    return documents, stats, score


def assign_donors(documents):
    """Shuffle eligible document groups independently at each absolute offset."""
    rng = random.Random(42)
    by_length = defaultdict(list)
    for index, document in enumerate(documents):
        document.donors = np.empty(document.pairs.shape[1], dtype=np.uint16)
        by_length[document.pairs.shape[1]].append(index)
    active = [index for index, document in enumerate(documents) if document.pairs.shape[1]]
    singleton_positions = 0
    for offset in range(max(document.pairs.shape[1] for document in documents)):
        if offset:
            for index in by_length[offset]:
                active.remove(index)
        if len(active) == 1:
            documents[active[0]].donors[offset] = active[0]
            singleton_positions += 1
            continue
        shuffled = active.copy()
        rng.shuffle(shuffled)
        for recipient, donor in zip(shuffled, shuffled[1:] + shuffled[:1]):
            documents[recipient].donors[offset] = donor
    return singleton_positions


def forced_pairs(document, documents, offset, length, device):
    donor_indices = document.donors[offset:offset + length]
    routed = np.empty((LAYERS, length, 2), dtype=np.uint8)
    for position, donor_index in enumerate(donor_indices):
        routed[:, position] = documents[int(donor_index)].pairs[:, offset + position]
    return torch.as_tensor(routed, dtype=torch.long, device=device).unsqueeze(1)


def reassigned_nll(model, documents, device, masks):
    total_nll = 0.0
    targets_seen = 0
    changed = torch.zeros(LAYERS, dtype=torch.int64)
    pair_histogram = torch.zeros(LAYERS, EXPERTS * EXPERTS, dtype=torch.int64)
    stats = RoutingStats(masks)
    model.eval()
    with torch.inference_mode(), capture_up_outputs(model) as ups:
        for document in documents:
            for inputs, targets, offset in map(block_parts, group_blocks(document.tokens)):
                ids = torch.as_tensor(inputs, dtype=torch.long, device=device).unsqueeze(0)
                targets = torch.as_tensor(targets, dtype=torch.long, device=device).unsqueeze(0)
                routes = forced_pairs(document, documents, offset, len(inputs), device)
                ups.clear()
                hidden = model.hidden(ids, forced_pairs=routes)
                observed = model.last_pairs.detach()
                if not torch.equal(observed, routes):
                    raise RuntimeError("forced routes did not reach every layer unchanged")
                natural = torch.as_tensor(
                    document.pairs[:, offset:offset + len(inputs)], device=device, dtype=torch.long
                ).unsqueeze(1)
                changed += (natural != routes).any(dim=-1).sum(dim=(1, 2)).cpu()
                stats.add(observed, ups)
                total_nll += nll_from_hidden(model, hidden, targets)
                targets_seen += targets.numel()
                for layer in range(LAYERS):
                    pair_histogram[layer] += torch.bincount(
                        pair_codes(observed[layer, 0]), minlength=EXPERTS * EXPERTS
                    ).cpu()
    return {
        "nll": total_nll / targets_seen,
        "total_nll": total_nll,
        "targets": targets_seen,
        "changed_route_fraction_by_layer": (changed / targets_seen).tolist(),
        "changed_route_fraction": changed.sum().item() / (LAYERS * targets_seen),
        "pair_histogram": pair_histogram.tolist(),
        "eligible_width_histogram": eligible_width_histogram(pair_histogram, masks),
        "post_reassignment_layers": stats,
    }


def eligible_width_histogram(pair_histogram, masks):
    result = []
    codes = torch.arange(EXPERTS * EXPERTS)
    left, right = torch.div(codes, EXPERTS, rounding_mode="floor"), codes % EXPERTS
    for layer in range(LAYERS):
        widths = (masks[layer, left] | masks[layer, right]).sum(dim=-1)
        histogram = defaultdict(int)
        for width, count in zip(widths.tolist(), pair_histogram[layer].tolist()):
            if count:
                histogram[width] += count
        result.append(dict(sorted(histogram.items())))
    return result


def pair_histogram_for_documents(documents):
    pairs = torch.zeros(LAYERS, EXPERTS * EXPERTS, dtype=torch.int64)
    for document in documents:
        routes = torch.from_numpy(document.pairs)
        for layer in range(LAYERS):
            pairs[layer] += torch.bincount(pair_codes(routes[layer]), minlength=EXPERTS * EXPERTS)
    return pairs


ROUTED_ARMS = tuple(name for name, config in ARM_CONFIGS.items() if config.expert)


def load_model(root, arm, device):
    checkpoint_path = root / f"{arm}.pt"
    payload = torch.load(checkpoint_path, map_location="meta", weights_only=False)
    if set(("model", "update")) - payload.keys():
        raise RuntimeError(f"{checkpoint_path.name} must contain model and completed update")
    from nanochat.wide_decode import load_wide_checkpoint
    model, checkpoint = load_wide_checkpoint(checkpoint_path, arm=arm, device=device)
    return model, int(checkpoint["update"]), checkpoint_path.resolve()


def static_mask_diagnostic(model, masks, initial_masks):
    if not model.static_masks:
        return None
    changes = (masks.cpu() ^ initial_masks.cpu()).sum(dim=(1, 2))
    return {
        "configured_static_masks": True,
        "membership_unchanged_from_initial": not bool(changes.any()),
        "membership_changes_by_layer": changes.tolist(),
        "mask_scores_trainable": any(block.scores.requires_grad for block in model.blocks),
        "unreachable_channels_by_layer": (~masks.cpu().any(dim=1)).sum(dim=1).tolist(),
        "initial_unreachable_channels_by_layer": (~initial_masks.cpu().any(dim=1)).sum(dim=1).tolist(),
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="campaign output directory containing arm checkpoints")
    parser.add_argument("--data-root", type=Path, help="directory containing fineweb-followup evaluation data")
    parser.add_argument("--arm", choices=ROUTED_ARMS, default="soe")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--milestone", action="store_true")
    mode.add_argument("--final", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    root = args.root.resolve()
    data_root = (args.data_root or root.parent).resolve()
    model, update, checkpoint_path = load_model(root, args.arm, args.device)
    if args.final and update != FINAL_UPDATE:
        raise RuntimeError(f"--final requires update {FINAL_UPDATE}, found {update}")
    if args.milestone and update not in (2064, 8256):
        raise RuntimeError(f"--milestone requires update 2064 or 8256, found {update}")
    from scripts.wide_quality import TEXT_EXPECTED, iter_text_groups
    initial = make_wide_model(args.arm)
    masks = model_masks(model).cpu()
    initial_masks = model_masks(initial).cpu()
    documents, stats, natural_nll = natural_routes(
        model, iter_text_groups(data_root, "dev"), args.device, masks, score_nll=args.final
    )
    if len(documents) != TEXT_EXPECTED["dev"]["distinct_documents"]:
        raise RuntimeError("route diagnostics did not cover every unique development text")
    report = {
        "arm": args.arm,
        "variant": model.variant,
        "expert_width": model.expert_width,
        "density": model.density,
        "static_masks": model.static_masks,
        "checkpoint": str(checkpoint_path),
        "data_root": str(data_root),
        "update": update,
        "split": "dev",
        "unique_documents": len(documents),
        "layers": stats.report(initial, initial_masks, model),
    }
    static_diagnostic = static_mask_diagnostic(model, masks, initial_masks)
    if static_diagnostic is not None:
        report["static_mask_diagnostic"] = static_diagnostic
    if args.final:
        natural_pairs = pair_histogram_for_documents(documents)
        natural_pair_list = natural_pairs.tolist()
        natural_widths = eligible_width_histogram(natural_pairs, masks)
        singleton_positions = assign_donors(documents)
        reassigned = reassigned_nll(model, documents, args.device, masks)
        if natural_nll is None or natural_nll["targets"] != reassigned["targets"]:
            raise RuntimeError("natural and reassigned NLL denominators differ")
        same_pairs = natural_pair_list == reassigned["pair_histogram"]
        same_widths = natural_widths == reassigned["eligible_width_histogram"]
        if not same_pairs or not same_widths:
            raise RuntimeError("reassignment failed to preserve pair or eligible-width distributions")
        if any(document.donors is None for document in documents):
            raise RuntimeError("missing document donor map")
        nll_delta = reassigned["nll"] - natural_nll["nll"]
        report["cross_document_reassignment"] = {
            "seed": 42,
            "absolute_offset": True,
            "same_donor_for_all_layers": True,
            "singleton_offsets_unchanged": singleton_positions,
            "pair_histogram_preserved": same_pairs,
            "eligible_width_histogram_preserved": same_widths,
            "natural": natural_nll,
            "reassigned": {
                key: value for key, value in reassigned.items()
                if key != "post_reassignment_layers"
            },
            "reassigned_minus_natural_nll": nll_delta,
            "reassigned_minus_natural_percent": 100 * nll_delta / natural_nll["nll"],
            "post_reassignment_layers": reassigned["post_reassignment_layers"].report(initial, initial_masks, model),
        }
    name = f"routes-u{update:06d}.json" if args.arm == "soe" else f"routes-{args.arm}-u{update:06d}.json"
    path = root / name
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(path), "update": update, "final": args.final}))


if __name__ == "__main__":
    main()
