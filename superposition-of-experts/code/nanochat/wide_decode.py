"""Cached dense and hard-routed sparse inference for the wide scratch models."""

from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from nanochat.wide_kernel import (
    wide_decode_attention,
    wide_router_pair_ids,
    wide_sparse_mlp,
)

from nanochat.wide_model import HEADS, HEAD_DIM


EXPERTS = 16
PACKED_INDEX_TILE = 8


class _TransposedDown(nn.Module):
    def __init__(self, weight: Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight


def _rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    left, right = x.chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)


def _pair_ids(expert_ids: Tensor) -> Tensor:
    ordered = expert_ids.sort(dim=-1).values
    left, right = ordered.unbind(dim=-1)
    return left * (2 * EXPERTS - left - 1) // 2 + right - left - 1


@dataclass
class DecodeDiagnostics:
    routes: list[Tensor]
    router_margins: list[Tensor]
    eligible_widths: list[Tensor]
    post_relu_nonzero: list[Tensor]
    mlp_inputs: list[Tensor]
    layer_outputs: list[Tensor]


class WideKVCache:
    """Preallocated per-layer KV storage with an exact shared sequence length."""

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
        *,
        graph_mode: bool = False,
        heads: int = HEADS,
    ) -> None:
        shape = (num_layers, batch_size, max_seq_len, heads, HEAD_DIM)
        self.key = torch.zeros(shape, device=device, dtype=dtype)
        self.value = torch.zeros_like(self.key)
        self.length = 0
        self.max_seq_len = max_seq_len
        self.batch_size = batch_size
        self.graph_mode = graph_mode
        self.graph_pos = torch.zeros(1, device=device, dtype=torch.long)
        self.positions = torch.arange(max_seq_len, device=device)
        attention_chunk = 32 if max_seq_len <= 256 else 64
        attention_splits = (max_seq_len + attention_chunk - 1) // attention_chunk
        self.attention_partial = torch.empty(
            num_layers, heads, attention_splits, HEAD_DIM,
            device=device, dtype=torch.float32,
        )
        self.attention_stats = torch.empty(
            num_layers, heads, attention_splits, 2,
            device=device, dtype=torch.float32,
        )

    def reset(self) -> None:
        self.key.zero_()
        self.value.zero_()
        self.graph_pos.zero_()
        self.length = 0

    def repeat_batch(self, batch_size: int) -> "WideKVCache":
        if self.batch_size != 1:
            raise ValueError("repeat_batch requires a batch-one source cache")
        out = WideKVCache(
            self.key.shape[0],
            batch_size,
            self.max_seq_len,
            self.key.device,
            self.key.dtype,
            heads=self.key.shape[-2],
        )
        out.key[:, :, : self.length].copy_(self.key[:, :, : self.length].expand(-1, batch_size, -1, -1, -1))
        out.value[:, :, : self.length].copy_(self.value[:, :, : self.length].expand(-1, batch_size, -1, -1, -1))
        out.length = self.length
        return out


class SparseDecoder:
    """Run a WideModel with a dense, dense-masked, or sparse MLP backend.

    An expert model with ``sparse=False`` is the dense-masked numerical
    reference. An expert model with ``sparse=True`` gathers only the active up
    rows and down columns. A non-expert model always executes its dense MLP.
    """

    def __init__(self, model: nn.Module, sparse: bool = True, max_seq_len: int | None = None) -> None:
        self.model = model.eval()
        self.device = model.emb.weight.device
        self.blocks = model.blocks_at_depth()
        self.num_layers = len(self.blocks)
        self.expert = hasattr(model.blocks[0], "router")
        self.sparse = sparse and self.expert
        self.max_seq_len = max_seq_len or int(model.c.shape[0])
        if self.max_seq_len > model.c.shape[0]:
            raise ValueError(f"max_seq_len {self.max_seq_len} exceeds RoPE table {model.c.shape[0]}")
        self.compute_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.expert_masks: list[Tensor] = []
        self.pair_masks: list[Tensor] = []
        self.packed_indices: list[Tensor] = []
        self.pair_lengths: list[Tensor] = []
        if self.expert:
            self._prepare_masks()

    def _prepare_masks(self) -> None:
        pairs = torch.combinations(torch.arange(EXPERTS, device=self.device), r=2)
        for block in self.model.blocks:
            if block.router.weight.dtype != torch.float32:
                raise TypeError("router weights must remain FP32 for inference")
            masks = block.hard_masks().detach()
            unions = masks[pairs[:, 0]] | masks[pairs[:, 1]]
            lengths = unions.sum(dim=1, dtype=torch.int16)
            max_union = min(block.scores.shape[1], 2 * block.expert_width)
            packed_width = ((max_union + PACKED_INDEX_TILE - 1) // PACKED_INDEX_TILE) * PACKED_INDEX_TILE
            packed = torch.zeros((len(pairs), packed_width), device=self.device, dtype=torch.int16)
            for pair_id in range(len(pairs)):
                indices = unions[pair_id].nonzero(as_tuple=True)[0]
                packed[pair_id, : indices.numel()] = indices.to(torch.int16)
            self.expert_masks.append(masks)
            self.pair_masks.append(unions)
            self.packed_indices.append(packed)
            self.pair_lengths.append(lengths)
        repeats = self.num_layers // len(self.model.blocks)
        self.expert_masks *= repeats
        self.pair_masks *= repeats
        self.packed_indices *= repeats
        self.pair_lengths *= repeats

    @property
    def packed_index_bytes(self) -> int:
        physical_tables = self.packed_indices[:len(self.model.blocks)]
        return sum(table.numel() * table.element_size() for table in physical_tables)

    @property
    def packed_table_width(self) -> int:
        return self.packed_indices[0].shape[1] if self.packed_indices else 0

    def new_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        *,
        graph_mode: bool = False,
    ) -> WideKVCache:
        return WideKVCache(
            self.num_layers,
            batch_size,
            max_seq_len or self.max_seq_len,
            self.device,
            self.compute_dtype,
            graph_mode=graph_mode,
            heads=self.blocks[0].heads,
        )

    def _autocast(self):
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _routes(
        self, block: nn.Module, z: Tensor, diagnostics: bool
    ) -> tuple[Tensor | None, Tensor, Tensor | None]:
        if self.device.type == "cuda" and not diagnostics:
            return None, wide_router_pair_ids(z, block.router.weight), None
        old_precision = None
        old_tf32 = None
        if self.device.type == "cuda":
            if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
                old_precision = torch.backends.cuda.matmul.fp32_precision
                torch.backends.cuda.matmul.fp32_precision = "ieee"
            else:
                old_tf32 = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.autocast(self.device.type, enabled=False):
                logits = F.linear(z.float(), block.router.weight.float())
        finally:
            if old_precision is not None:
                torch.backends.cuda.matmul.fp32_precision = old_precision
            elif old_tf32 is not None:
                torch.backends.cuda.matmul.allow_tf32 = old_tf32
        ranking = torch.argsort(logits, dim=-1, descending=True, stable=True)
        experts = ranking[..., :2]
        margins = None
        if diagnostics:
            ranked = logits.gather(-1, ranking[..., :3])
            margins = torch.stack((ranked[..., 0] - ranked[..., 1], ranked[..., 1] - ranked[..., 2]), dim=-1)
        return experts, _pair_ids(experts), margins

    def _sparse_mlp(
        self, block: nn.Module, z: Tensor, layer: int, pair_ids: Tensor, diagnostics: bool
    ) -> tuple[Tensor, Tensor | None]:
        shape = z.shape
        flat_z = z.reshape(-1, shape[-1])
        flat_pairs = pair_ids.reshape(-1)
        out = torch.empty_like(flat_z)
        nonzero = torch.empty(flat_pairs.shape, device=z.device, dtype=torch.int32) if diagnostics else None
        for pair_id in flat_pairs.unique().tolist():
            rows = (flat_pairs == pair_id).nonzero(as_tuple=True)[0]
            length = int(self.pair_lengths[layer][pair_id])
            active = self.packed_indices[layer][pair_id, :length].long()
            acts = F.relu(F.linear(flat_z.index_select(0, rows), block.up.weight.index_select(0, active)))
            projected = acts @ block.down.weight.index_select(0, active)
            out.index_copy_(0, rows, projected)
            if diagnostics:
                nonzero.index_copy_(0, rows, (acts != 0).sum(dim=-1, dtype=torch.int32))
        return out.reshape(shape), None if nonzero is None else nonzero.reshape(shape[:-1])

    def _padded_sparse_mlp(
        self, block: nn.Module, z: Tensor, layer: int, pair_ids: Tensor, diagnostics: bool
    ) -> tuple[Tensor, Tensor | None]:
        return wide_sparse_mlp(
            z,
            block.up.weight,
            block.down.weight,
            self.packed_indices[layer],
            self.pair_lengths[layer],
            pair_ids,
            count_nonzero=diagnostics,
        )

    def _dense_masked_mlp(
        self, block: nn.Module, z: Tensor, layer: int, pair_ids: Tensor, diagnostics: bool
    ) -> tuple[Tensor, Tensor | None]:
        acts = F.relu(block.up(z))
        mask = self.pair_masks[layer].index_select(0, pair_ids.reshape(-1)).reshape(*pair_ids.shape, -1)
        acts = acts * mask.to(acts.dtype)
        nonzero = (acts != 0).sum(dim=-1, dtype=torch.int32) if diagnostics else None
        return block.down(acts), nonzero

    def _attention(
        self,
        block: nn.Module,
        x: Tensor,
        layer: int,
        cache: WideKVCache | None,
        *,
        graph_mode: bool,
    ) -> Tensor:
        batch, tokens, _ = x.shape
        q, k, v = block.qkv(block.an(x)).view(batch, tokens, 3, block.heads, HEAD_DIM).permute(2, 0, 3, 1, 4)
        if graph_mode:
            positions = cache.graph_pos
        else:
            start = 0 if cache is None else cache.length
            positions = torch.arange(start, start + tokens, device=x.device)

        if cache is None:
            cos = self.model.c.index_select(0, positions).to(q.dtype)[None, None]
            sin = self.model.s.index_select(0, positions).to(q.dtype)[None, None]
            q = _rotary(q, cos, sin)
            k = _rotary(k, cos, sin)
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=tokens > 1)
        elif graph_mode:
            attended = wide_decode_attention(
                q,
                k,
                v,
                self.model.c,
                self.model.s,
                cache.key[layer],
                cache.value[layer],
                cache.graph_pos,
                cache.attention_partial[layer],
                cache.attention_stats[layer],
            )
        else:
            cos = self.model.c.index_select(0, positions).to(q.dtype)[None, None]
            sin = self.model.s.index_select(0, positions).to(q.dtype)[None, None]
            q = _rotary(q, cos, sin)
            k = _rotary(k, cos, sin)
            end = cache.length + tokens
            if end > cache.max_seq_len:
                raise ValueError(f"cache capacity {cache.max_seq_len} is smaller than requested length {end}")
            cache.key[layer, :, cache.length : end].copy_(k.transpose(1, 2))
            cache.value[layer, :, cache.length : end].copy_(v.transpose(1, 2))
            keys = cache.key[layer, :, :end].transpose(1, 2)
            values = cache.value[layer, :, :end].transpose(1, 2)
            if tokens == 1:
                attended = F.scaled_dot_product_attention(q, keys, values)
            elif cache.length == 0:
                attended = F.scaled_dot_product_attention(q, keys, values, is_causal=True)
            else:
                query_pos = torch.arange(cache.length, end, device=x.device)
                key_pos = torch.arange(end, device=x.device)
                mask = (key_pos[None, :] <= query_pos[:, None])[None, None]
                attended = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
        return block.o(attended.transpose(1, 2).reshape(batch, tokens, -1))

    def _forward(
        self,
        ids: Tensor,
        cache: WideKVCache | None,
        *,
        sparse: bool,
        graph_mode: bool,
        diagnostics: bool,
        last_logits_only: bool,
    ) -> Tensor | tuple[Tensor, DecodeDiagnostics]:
        if ids.ndim != 2:
            raise ValueError("ids must have shape [batch, tokens]")
        if cache is not None and ids.shape[0] != cache.batch_size:
            raise ValueError("ids batch size does not match the cache")
        if graph_mode and (ids.shape != (1, 1) or not cache.graph_mode):
            raise ValueError("graph mode requires a graph cache and ids shaped [1, 1]")

        trace = DecodeDiagnostics([], [], [], [], [], [])
        with self._autocast():
            x = self.model.emb(ids).to(self.compute_dtype)
            for layer, block in enumerate(self.blocks):
                x = x + self._attention(block, x, layer, cache, graph_mode=graph_mode)
                z = block.fn(x)
                if diagnostics:
                    trace.mlp_inputs.append(z.detach().clone())
                if self.expert:
                    experts, pair_ids, margins = self._routes(block, z, diagnostics)
                    if sparse:
                        if graph_mode or (z.device.type == "cuda" and z.shape[1] == 1):
                            mlp, nonzero = self._padded_sparse_mlp(block, z, layer, pair_ids, diagnostics)
                        else:
                            mlp, nonzero = self._sparse_mlp(block, z, layer, pair_ids, diagnostics)
                    else:
                        mlp, nonzero = self._dense_masked_mlp(block, z, layer, pair_ids, diagnostics)
                    if diagnostics:
                        trace.routes.append(experts.detach().clone())
                        trace.router_margins.append(margins.detach().clone())
                        widths = self.pair_lengths[layer].index_select(0, pair_ids.reshape(-1))
                        trace.eligible_widths.append(widths.reshape(pair_ids.shape).detach().clone())
                        trace.post_relu_nonzero.append(nonzero.detach().clone())
                else:
                    acts = F.relu(block.up(z))
                    mlp = block.down(acts)
                    if diagnostics:
                        trace.post_relu_nonzero.append((acts != 0).sum(dim=-1, dtype=torch.int32).detach().clone())
                x = x + mlp
                if diagnostics:
                    trace.layer_outputs.append(x.detach().clone())
            output = x[:, -1:] if last_logits_only else x
            logits = F.linear(self.model.norm(output), self.model.emb.weight)
        if cache is not None and not graph_mode:
            cache.length += ids.shape[1]
        return (logits, trace) if diagnostics else logits

    @torch.inference_mode()
    def forward(
        self,
        ids: Tensor,
        cache: WideKVCache | None = None,
        *,
        sparse: bool | None = None,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, DecodeDiagnostics]:
        backend = self.sparse if sparse is None else sparse and self.expert
        return self._forward(
            ids,
            cache,
            sparse=backend,
            graph_mode=False,
            diagnostics=return_diagnostics,
            last_logits_only=False,
        )

    @torch.inference_mode()
    def prefill(self, ids: Tensor, cache: WideKVCache, *, sparse: bool | None = None) -> Tensor:
        """Fill KV state and return only the last-position logits.

        Multi-token expert prefill uses the faster dense-masked projection.
        Cached single-token calls use the active-row sparse kernel.
        """
        backend = self.sparse if sparse is None else sparse and self.expert
        if backend and ids.shape[1] > 1:
            backend = False
        return self._forward(
            ids,
            cache,
            sparse=backend,
            graph_mode=False,
            diagnostics=False,
            last_logits_only=True,
        )

    @torch.inference_mode()
    def step(self, ids: Tensor, cache: WideKVCache, *, sparse: bool | None = None) -> Tensor:
        if ids.shape[1] != 1:
            raise ValueError("step accepts exactly one token per row")
        return self.forward(ids, cache, sparse=sparse)

    @torch.inference_mode()
    def score_continuations(
        self,
        prefix_ids: Sequence[int] | Tensor,
        continuation_ids: Sequence[Sequence[int]],
        *,
        sparse: bool | None = None,
    ) -> list[float]:
        if not continuation_ids or any(len(choice) == 0 for choice in continuation_ids):
            raise ValueError("score_continuations requires one or more non-empty continuations")
        prefix = torch.as_tensor(prefix_ids, device=self.device, dtype=torch.long).reshape(1, -1)
        if prefix.shape[1] == 0:
            raise ValueError("prefix_ids must not be empty")
        longest = max(map(len, continuation_ids))
        cache = self.new_cache(1, prefix.shape[1] + longest)
        logits = self.prefill(prefix, cache, sparse=sparse)[:, -1]
        choices = len(continuation_ids)
        cache = cache.repeat_batch(choices)
        logits = logits.expand(choices, -1)
        scores = torch.zeros(choices, device=self.device, dtype=torch.float64)
        pad = continuation_ids[0][0]
        for offset in range(longest):
            active = torch.tensor([offset < len(choice) for choice in continuation_ids], device=self.device)
            targets = torch.tensor(
                [choice[offset] if offset < len(choice) else pad for choice in continuation_ids],
                device=self.device,
                dtype=torch.long,
            )
            token_ll = F.log_softmax(logits.float(), dim=-1).gather(1, targets[:, None]).squeeze(1)
            scores += torch.where(active, token_ll.double(), 0.0)
            if offset + 1 < longest:
                logits = self.step(targets[:, None], cache, sparse=sparse)[:, -1]
        return scores.cpu().tolist()


class CUDAGraphDecode:
    """One reusable batch-one, one-token CUDA graph bound to one KV cache."""

    def __init__(self, decoder: SparseDecoder, max_seq_len: int, *, sparse: bool | None = None) -> None:
        if decoder.device.type != "cuda":
            raise ValueError("CUDAGraphDecode requires CUDA")
        torch.cuda.synchronize()
        full_setup_start = time.perf_counter()
        self.decoder = decoder
        self.sparse = decoder.sparse if sparse is None else sparse and decoder.expert
        self.cache = decoder.new_cache(1, max_seq_len, graph_mode=True)
        self.ids = torch.zeros((1, 1), device=decoder.device, dtype=torch.long)
        self.graph = torch.cuda.CUDAGraph()

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self.cache.graph_pos.zero_()
                decoder._forward(
                    self.ids,
                    self.cache,
                    sparse=self.sparse,
                    graph_mode=True,
                    diagnostics=False,
                    last_logits_only=True,
                )
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self.cache.reset()

        capture_start = time.perf_counter()
        with torch.cuda.graph(self.graph):
            self.logits = decoder._forward(
                self.ids,
                self.cache,
                sparse=self.sparse,
                graph_mode=True,
                diagnostics=False,
                last_logits_only=True,
            )
        torch.cuda.synchronize()
        self.capture_ms = (time.perf_counter() - capture_start) * 1000
        self.cache.reset()
        torch.cuda.synchronize()
        self.setup_ms = (time.perf_counter() - full_setup_start) * 1000

    def reset(self) -> None:
        self.cache.reset()

    def prefill(self, ids: Tensor) -> Tensor:
        return self.decoder.prefill(ids, self.cache, sparse=self.sparse)

    def step(self, ids: Tensor) -> Tensor:
        if ids.shape != (1, 1):
            raise ValueError("CUDA graph decode accepts ids shaped [1, 1]")
        position = self.cache.length
        if position >= self.cache.max_seq_len:
            raise ValueError("CUDA graph cache is full")
        self.ids.copy_(ids)
        self.cache.graph_pos.fill_(position)
        self.graph.replay()
        self.cache.length = position + 1
        return self.logits


def load_wide_checkpoint(
    path: str | Path,
    arm: str | bool | None = None,
    device: str | torch.device = "cuda",
    *,
    expert: bool | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a trainer checkpoint for an explicit or checkpoint-recorded arm."""
    from nanochat.wide_model import make_wide_model

    checkpoint = torch.load(Path(path), map_location="cpu")
    if not isinstance(checkpoint, dict) or "model" not in checkpoint or "update" not in checkpoint:
        raise ValueError(f"{path} is not a wide trainer checkpoint")
    if isinstance(arm, bool):
        if expert is not None:
            raise ValueError("pass either a positional expert flag or expert=, not both")
        expert = arm
        arm = None
    if arm is not None and expert is not None:
        raise ValueError("pass arm or expert=, not both")
    config = checkpoint.get("config")
    if config is not None and not isinstance(config, dict):
        raise ValueError("checkpoint config must be a dictionary")
    checkpoint_arm = checkpoint.get("arm")
    if checkpoint_arm is None and isinstance(config, dict):
        checkpoint_arm = config.get("variant") or config.get("arm")
    requested_arm = arm
    if requested_arm is None and expert is not None:
        requested_arm = "soe" if expert else "dense"
    if requested_arm is not None and checkpoint_arm is not None and requested_arm != checkpoint_arm:
        raise ValueError(f"requested arm {requested_arm!r} does not match checkpoint arm {checkpoint_arm!r}")
    resolved_arm = requested_arm or checkpoint_arm
    if resolved_arm is None:
        raise ValueError("checkpoint has no arm metadata; pass arm or the legacy expert flag")
    state = {key.removeprefix("_orig_mod."): value for key, value in checkpoint["model"].items()}
    model = make_wide_model(resolved_arm)
    if isinstance(config, dict) and config != model.checkpoint_config():
        raise ValueError("checkpoint model config does not match the requested arm")
    if config is None and resolved_arm not in {"dense", "soe"}:
        raise ValueError(f"checkpoint for {resolved_arm!r} lacks required model config")
    model.load_state_dict(state, strict=True)
    prepare_inference_model(model, device)
    if model.expert and any(block.router.weight.dtype != torch.float32 for block in model.blocks):
        raise TypeError("checkpoint did not preserve FP32 router weights")
    return model, checkpoint


def prepare_inference_model(model: nn.Module, device: str | torch.device = "cuda") -> nn.Module:
    """Use BF16 CUDA backbone weights without rounding routers or scores."""
    target_device = torch.device(device)
    backbone_dtype = torch.bfloat16 if target_device.type == "cuda" else torch.float32
    model.to(target_device)
    for name, parameter in model.named_parameters():
        if name.endswith(".router.weight") or name.endswith(".scores"):
            if parameter.dtype != torch.float32:
                raise TypeError(f"{name} must be FP32 before inference conversion")
        else:
            parameter.data = parameter.data.to(backbone_dtype)
    for block in model.blocks:
        if not isinstance(block.down, _TransposedDown):
            block.down = _TransposedDown(block.down.weight.detach().T.contiguous())
    model.eval()
    return model
