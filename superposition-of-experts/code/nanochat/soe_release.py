"""Load portable Wide SoE inference releases."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import tiktoken
import torch
from safetensors.torch import load_file

from nanochat.wide_decode import SparseDecoder, prepare_inference_model
from nanochat.wide_model import (
    CONTEXT,
    EXPERTS,
    HEADS,
    HIDDEN,
    LAYERS,
    VOCAB_SIZE,
    WIDTH,
    make_wide_model,
)


FORMAT = "bellflower-soe-v1"
MASK_ENCODING = "u8-lsb-first"


def pack_expert_masks(masks: torch.Tensor) -> torch.Tensor:
    """Pack Boolean expert-channel masks into least-significant-bit-first bytes."""
    if masks.ndim != 2 or masks.dtype != torch.bool:
        raise ValueError("expert masks must be a two-dimensional Boolean tensor")
    experts, channels = masks.shape
    padded_channels = (channels + 7) // 8 * 8
    padded = torch.zeros((experts, padded_channels), dtype=torch.bool, device=masks.device)
    padded[:, :channels] = masks
    weights = (1 << torch.arange(8, device=masks.device, dtype=torch.int16)).reshape(1, 1, 8)
    return (padded.reshape(experts, -1, 8).to(torch.int16) * weights).sum(-1).to(torch.uint8)


def unpack_expert_masks(packed: torch.Tensor, channels: int) -> torch.Tensor:
    """Restore Boolean expert-channel masks from least-significant-bit-first bytes."""
    if packed.ndim != 2 or packed.dtype != torch.uint8:
        raise ValueError("packed expert masks must be a two-dimensional uint8 tensor")
    if channels < 1 or packed.shape[1] != (channels + 7) // 8:
        raise ValueError("packed expert-mask width does not match the declared channel count")
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    unpacked = ((packed.unsqueeze(-1) >> shifts) & 1).to(torch.bool).reshape(packed.shape[0], -1)
    if unpacked.shape[1] > channels and unpacked[:, channels:].any():
        raise ValueError("packed expert masks have nonzero tail bits")
    return unpacked[:, :channels]


class ReleaseTokenizer:
    def __init__(self, encoding: tiktoken.Encoding, bos_token: str) -> None:
        self.encoding = encoding
        self.bos_token = bos_token

    @classmethod
    def from_directory(cls, root: str | Path) -> "ReleaseTokenizer":
        root = Path(root)
        config = json.loads((root / "tokenizer_config.json").read_text(encoding="utf-8"))
        if config.get("format") != "tiktoken-bpe-v1":
            raise ValueError("unsupported tokenizer format")
        ranks = {}
        for line in (root / "tokenizer.tiktoken").read_bytes().splitlines():
            token, rank = line.split()
            ranks[base64.b64decode(token)] = int(rank)
        encoding = tiktoken.Encoding(
            name=config["name"],
            pat_str=config["pattern"],
            mergeable_ranks=ranks,
            special_tokens={key: int(value) for key, value in config["special_tokens"].items()},
        )
        if encoding.n_vocab != int(config["vocab_size"]):
            raise ValueError("tokenizer vocabulary does not match tokenizer_config.json")
        return cls(encoding, config["bos_token"])

    @property
    def bos_token_id(self) -> int:
        return self.encoding.encode_single_token(self.bos_token)

    def encode(self, text: str, *, prepend_bos: bool = False) -> list[int]:
        ids = self.encoding.encode_ordinary(text)
        return [self.bos_token_id, *ids] if prepend_bos else ids

    def decode(self, ids: list[int] | torch.Tensor) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.reshape(-1).tolist()
        return self.encoding.decode(ids)


@dataclass
class ReleaseBundle:
    root: Path
    config: dict[str, Any]
    model: torch.nn.Module
    tokenizer: ReleaseTokenizer

    def decoder(self, *, sparse: bool = True, max_seq_len: int | None = None) -> SparseDecoder:
        return SparseDecoder(self.model, sparse=sparse, max_seq_len=max_seq_len)


def _validate_config(config: dict[str, Any]) -> None:
    expected = {
        "release_format": FORMAT,
        "hidden_size": WIDTH,
        "intermediate_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "vocab_size": VOCAB_SIZE,
        "max_position_embeddings": CONTEXT,
    }
    mismatches = {key: (config.get(key), value) for key, value in expected.items() if config.get(key) != value}
    if mismatches:
        raise ValueError(f"release configuration does not match this runtime: {mismatches}")
    soe = config.get("soe")
    if not isinstance(soe, dict) or soe.get("mask_encoding") != MASK_ENCODING:
        raise ValueError("release has no supported SoE specification")
    if soe.get("enabled") and (soe.get("num_experts") != EXPERTS or soe.get("top_k") != 2):
        raise ValueError("release expert configuration is unsupported")


def load_release(root: str | Path, device: str | torch.device = "cpu") -> ReleaseBundle:
    """Load an inference-only release and reconstruct its frozen expert filters."""
    root = Path(root).resolve()
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    _validate_config(config)
    tensors = load_file(root / "model.safetensors", device="cpu")
    variant = config["variant"]
    model = make_wide_model(variant)
    expert = bool(config["soe"]["enabled"])

    masks_by_layer: dict[int, torch.Tensor] = {}
    state: dict[str, torch.Tensor] = {}
    for name, tensor in tensors.items():
        if name.endswith(".expert_mask_bits"):
            layer = int(name.split(".")[1])
            masks_by_layer[layer] = unpack_expert_masks(tensor, HIDDEN)
        else:
            state[name] = tensor

    result = model.load_state_dict(state, strict=False, assign=True)
    expected_missing = {f"blocks.{layer}.scores" for layer in range(LAYERS)} if expert else set()
    if set(result.missing_keys) != expected_missing or result.unexpected_keys:
        raise ValueError(
            f"release tensor mismatch: missing={result.missing_keys}, unexpected={result.unexpected_keys}"
        )

    if expert:
        if set(masks_by_layer) != set(range(LAYERS)):
            raise ValueError("release does not contain one expert mask table per layer")
        for layer, block in enumerate(model.blocks):
            masks = masks_by_layer[layer]
            expected_width = int(config["soe"]["expert_width"])
            if not torch.equal(masks.sum(1), torch.full((EXPERTS,), expected_width)):
                raise ValueError(f"layer {layer} expert masks have the wrong cardinality")
            block.scores.data.fill_(-1.0)
            block.scores.data.masked_fill_(masks, 1.0)
            block.scores.requires_grad_(False)
            block.invalidate_mask_cache()
            if not torch.equal(block.hard_masks(), masks):
                raise AssertionError(f"layer {layer} frozen masks were not reconstructed exactly")
    elif masks_by_layer:
        raise ValueError("dense release unexpectedly contains expert masks")

    prepare_inference_model(model, device)
    tokenizer = ReleaseTokenizer.from_directory(root)
    return ReleaseBundle(root=root, config=config, model=model, tokenizer=tokenizer)
