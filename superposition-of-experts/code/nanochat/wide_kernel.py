"""Triton decode kernel for the hard-routed WideSoE MLP."""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


WIDTH = 512
EXPERTS = 16


if triton is not None:

    @triton.jit
    def _wide_decode_attention_parts(
        q,
        k,
        v,
        cosine,
        sine,
        key_cache,
        value_cache,
        position_ptr,
        partial,
        stats,
        HEADS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        SPLITS: tl.constexpr,
        TOKENS_PER_SPLIT: tl.constexpr,
    ):
        head = tl.program_id(0)
        split = tl.program_id(1)
        position = tl.load(position_ptr)
        dimensions = tl.arange(0, HEAD_DIM)
        tokens = split * TOKENS_PER_SPLIT + tl.arange(0, TOKENS_PER_SPLIT)
        slot = head * SPLITS + split
        if split * TOKENS_PER_SPLIT <= position:
            half = HEAD_DIM // 2
            rotary_dimensions = dimensions % half
            cos = tl.load(cosine + position * half + rotary_dimensions)
            sin = tl.load(sine + position * half + rotary_dimensions)
            query_left = tl.load(q + head * HEAD_DIM + rotary_dimensions)
            query_right = tl.load(q + head * HEAD_DIM + half + rotary_dimensions)
            key_left = tl.load(k + head * HEAD_DIM + rotary_dimensions)
            key_right = tl.load(k + head * HEAD_DIM + half + rotary_dimensions)
            query = tl.where(
                dimensions < half,
                (query_left * cos).to(tl.bfloat16)
                - (query_right * sin).to(tl.bfloat16),
                (query_right * cos).to(tl.bfloat16)
                + (query_left * sin).to(tl.bfloat16),
            ).to(tl.bfloat16)
            new_key = tl.where(
                dimensions < half,
                (key_left * cos).to(tl.bfloat16)
                - (key_right * sin).to(tl.bfloat16),
                (key_right * cos).to(tl.bfloat16)
                + (key_left * sin).to(tl.bfloat16),
            ).to(tl.bfloat16)
            new_value = tl.load(v + head * HEAD_DIM + dimensions)
            prior = tokens[:, None] < position
            keys = tl.load(
                key_cache
                + tokens[:, None] * HEADS * HEAD_DIM
                + head * HEAD_DIM
                + dimensions[None, :],
                mask=prior,
                other=0.0,
            )
            values = tl.load(
                value_cache
                + tokens[:, None] * HEADS * HEAD_DIM
                + head * HEAD_DIM
                + dimensions[None, :],
                mask=prior,
                other=0.0,
            )
            keys = tl.where(tokens[:, None] == position, new_key[None, :], keys)
            values = tl.where(tokens[:, None] == position, new_value[None, :], values)
            if split == 0:
                tl.store(
                    key_cache + position * HEADS * HEAD_DIM + head * HEAD_DIM + dimensions,
                    new_key,
                )
                tl.store(
                    value_cache + position * HEADS * HEAD_DIM + head * HEAD_DIM + dimensions,
                    new_value,
                )
            scores = (
                tl.sum(keys.to(tl.float32) * query[None, :], axis=1)
                * (1.4426950408889634 / (HEAD_DIM**0.5))
            )
            scores = tl.where(tokens <= position, scores, -float("inf"))
            peak = tl.max(scores, axis=0)
            probabilities = tl.exp2(scores - peak)
            scale = tl.sum(probabilities, axis=0)
            numerator = tl.sum(probabilities[:, None] * values.to(tl.float32), axis=0)
            tl.store(stats + slot * 2, peak)
            tl.store(stats + slot * 2 + 1, scale)
            tl.store(partial + slot * HEAD_DIM + dimensions, numerator)
        else:
            tl.store(stats + slot * 2, -float("inf"))
            tl.store(stats + slot * 2 + 1, 0.0)
            tl.store(
                partial + slot * HEAD_DIM + dimensions,
                tl.full((HEAD_DIM,), 0.0, tl.float32),
            )

    @triton.jit
    def _wide_decode_attention_merge(
        partial,
        stats,
        output,
        HEAD_DIM: tl.constexpr,
        SPLITS: tl.constexpr,
        PADDED_SPLITS: tl.constexpr,
        BLOCK_DIM: tl.constexpr,
    ):
        head = tl.program_id(0)
        dimensions = tl.program_id(1) * BLOCK_DIM + tl.arange(0, BLOCK_DIM)
        split = tl.arange(0, PADDED_SPLITS)
        slot = head * SPLITS + split
        peaks = tl.load(stats + slot * 2, mask=split < SPLITS, other=-float("inf"))
        weights = tl.exp2(peaks - tl.max(peaks, axis=0))
        scales = tl.load(stats + slot * 2 + 1, mask=split < SPLITS, other=0.0)
        numerator = tl.load(
            partial + slot[:, None] * HEAD_DIM + dimensions[None, :],
            mask=(split < SPLITS)[:, None],
            other=0.0,
        )
        tl.store(
            output + head * HEAD_DIM + dimensions,
            tl.sum(numerator * weights[:, None], axis=0)
            / tl.sum(weights * scales, axis=0),
        )

    @triton.jit
    def _wide_router_pairs(
        x,
        router_weight,
        pair_ids,
        WIDTH: tl.constexpr,
        EXPERTS: tl.constexpr,
    ):
        row = tl.program_id(0)
        experts = tl.arange(0, EXPERTS)
        totals = tl.zeros((EXPERTS,), tl.float32)
        for width_start in range(0, WIDTH, 128):
            width = width_start + tl.arange(0, 128)
            values = tl.load(x + row * WIDTH + width).to(tl.float32)
            weights = tl.load(
                router_weight + experts[:, None] * WIDTH + width[None, :]
            )
            totals += tl.sum(weights * values[None, :], axis=1)

        first_score = tl.max(totals, axis=0)
        first = tl.min(tl.where(totals == first_score, experts, EXPERTS), axis=0)
        remaining = tl.where(experts != first, totals, -float("inf"))
        second_score = tl.max(remaining, axis=0)
        second = tl.min(tl.where(remaining == second_score, experts, EXPERTS), axis=0)
        left = tl.minimum(first, second)
        right = tl.maximum(first, second)
        pair = left * (2 * EXPERTS - left - 1) // 2 + right - left - 1
        tl.store(pair_ids + row, pair)

    @triton.jit
    def _wide_active_up(
        x,
        up_weight,
        packed_indices,
        lengths,
        pair_ids,
        activations,
        WIDTH: tl.constexpr,
        MAX_ACTIVE: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_WIDTH: tl.constexpr,
    ):
        row = tl.program_id(1)
        positions = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        pair = tl.load(pair_ids + row).to(tl.int32)
        length = tl.load(lengths + pair).to(tl.int32)
        valid = positions < length
        channels = tl.load(
            packed_indices + pair * MAX_ACTIVE + positions,
            mask=valid,
            other=0,
        ).to(tl.int32)

        totals = tl.zeros((BLOCK_ROWS,), tl.float32)
        for width_start in range(0, WIDTH, BLOCK_WIDTH):
            width = width_start + tl.arange(0, BLOCK_WIDTH)
            values = tl.load(x + row * WIDTH + width).to(tl.float32)
            weights = tl.load(
                up_weight + channels[:, None] * WIDTH + width[None, :],
                mask=valid[:, None],
                other=0.0,
            ).to(tl.float32)
            totals += tl.sum(weights * values[None, :], axis=1)

        tl.store(
            activations + row * MAX_ACTIVE + positions,
            tl.maximum(totals, 0.0).to(tl.bfloat16),
            mask=valid,
        )

    @triton.jit
    def _wide_active_down(
        activations,
        down_weight,
        packed_indices,
        lengths,
        pair_ids,
        output,
        nonzero,
        COUNT_NONZERO: tl.constexpr,
        WIDTH: tl.constexpr,
        MAX_ACTIVE: tl.constexpr,
        BLOCK_OUTPUTS: tl.constexpr,
        BLOCK_ACTIVE: tl.constexpr,
    ):
        row = tl.program_id(1)
        output_block = tl.program_id(0)
        outputs = output_block * BLOCK_OUTPUTS + tl.arange(0, BLOCK_OUTPUTS)
        pair = tl.load(pair_ids + row).to(tl.int32)
        length = tl.load(lengths + pair).to(tl.int32)
        totals = tl.zeros((BLOCK_OUTPUTS,), tl.float32)
        if COUNT_NONZERO:
            nonzero_total = 0

        for active_start in range(0, MAX_ACTIVE, BLOCK_ACTIVE):
            positions = active_start + tl.arange(0, BLOCK_ACTIVE)
            valid = positions < length
            channels = tl.load(
                packed_indices + pair * MAX_ACTIVE + positions,
                mask=valid,
                other=0,
            ).to(tl.int32)
            values = tl.load(
                activations + row * MAX_ACTIVE + positions,
                mask=valid,
                other=0.0,
            ).to(tl.float32)
            contributing = valid & (values != 0.0)
            weights = tl.load(
                down_weight + channels[:, None] * WIDTH + outputs[None, :],
                mask=contributing[:, None],
                other=0.0,
            ).to(tl.float32)
            totals += tl.sum(weights * values[:, None], axis=0)
            if COUNT_NONZERO:
                nonzero_total += tl.sum(contributing.to(tl.int32), axis=0)

        tl.store(output + row * WIDTH + outputs, totals)
        if COUNT_NONZERO:
            tl.store(nonzero + row, nonzero_total, mask=output_block == 0)


def wide_router_pair_ids(
    x: Tensor,
    router_weight: Tensor,
    *,
    output: Tensor | None = None,
) -> Tensor:
    """Return stable top-two pair IDs for BF16 rows and an FP32 router."""
    if triton is None:
        raise RuntimeError("wide_router_pair_ids requires Triton")
    flat_x = x.reshape(-1, WIDTH)
    if output is None:
        output = torch.empty(x.shape[:-1], device=x.device, dtype=torch.int64)
    _wide_router_pairs[(flat_x.shape[0],)](
        flat_x,
        router_weight,
        output.reshape(-1),
        WIDTH=WIDTH,
        EXPERTS=EXPERTS,
        num_warps=8,
    )
    return output


def wide_decode_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cosine: Tensor,
    sine: Tensor,
    key_cache: Tensor,
    value_cache: Tensor,
    position: Tensor,
    partial: Tensor,
    stats: Tensor,
) -> Tensor:
    """Append one KV row and run exact batch-one multi-head decode attention."""
    if triton is None:
        raise RuntimeError("wide_decode_attention requires Triton")
    if q.shape != k.shape or q.shape != v.shape or q.ndim != 4 or q.shape[0] != 1 or q.shape[2:] != (1, 64):
        raise ValueError("decode attention expects q, k, and v shaped [1, heads, 1, 64]")
    heads, head_dim = q.shape[1], q.shape[-1]
    splits = partial.shape[1]
    tokens_per_split = triton.next_power_of_2(
        (key_cache.shape[1] + splits - 1) // splits
    )
    output = torch.empty_like(q)
    _wide_decode_attention_parts[(heads, splits)](
        q,
        k,
        v,
        cosine,
        sine,
        key_cache,
        value_cache,
        position,
        partial,
        stats,
        HEADS=heads,
        HEAD_DIM=head_dim,
        SPLITS=splits,
        TOKENS_PER_SPLIT=tokens_per_split,
        num_warps=4,
    )
    _wide_decode_attention_merge[(heads, triton.cdiv(head_dim, 32))](
        partial,
        stats,
        output,
        HEAD_DIM=head_dim,
        SPLITS=splits,
        PADDED_SPLITS=triton.next_power_of_2(splits),
        BLOCK_DIM=32,
        num_warps=4,
    )
    return output


def wide_sparse_mlp(
    x: Tensor,
    up_weight: Tensor,
    down_weight: Tensor,
    packed_indices: Tensor,
    lengths: Tensor,
    pair_ids: Tensor,
    *,
    count_nonzero: bool = False,
    activations: Tensor | None = None,
    output: Tensor | None = None,
    nonzero: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Run independent active-row MLPs without gathering either weight matrix.

    Inputs follow the WideSoE inference layout: BF16 ``x[..., 512]``,
    BF16 up and contiguous down weights ``[8192, 512]``,
    sorted int16 packed indices ``[120, padded union width]``, int16 lengths ``[120]``,
    and one contiguous pair id per flattened input row. Optional buffers let a
    caller keep all allocations outside a CUDA graph capture.
    """
    if triton is None:
        raise RuntimeError("wide_sparse_mlp requires Triton")

    flat_x = x.reshape(-1, WIDTH)
    flat_pairs = pair_ids.reshape(-1)
    rows = flat_x.shape[0]
    max_active = packed_indices.shape[1]
    if activations is None:
        activations = torch.empty((rows, max_active), device=x.device, dtype=torch.bfloat16)
    else:
        activations = activations.reshape(rows, max_active)
    if output is None:
        output = torch.empty_like(x)
    flat_output = output.reshape(rows, WIDTH)
    if count_nonzero:
        if nonzero is None:
            nonzero = torch.empty(x.shape[:-1], device=x.device, dtype=torch.int32)
        flat_nonzero = nonzero.reshape(-1)
    else:
        flat_nonzero = flat_pairs

    _wide_active_up[(triton.cdiv(max_active, 8), rows)](
        flat_x,
        up_weight,
        packed_indices,
        lengths,
        flat_pairs,
        activations,
        WIDTH=WIDTH,
        MAX_ACTIVE=max_active,
        BLOCK_ROWS=8,
        BLOCK_WIDTH=512,
        num_warps=4,
    )
    _wide_active_down[(triton.cdiv(WIDTH, 16), rows)](
        activations,
        down_weight,
        packed_indices,
        lengths,
        flat_pairs,
        flat_output,
        flat_nonzero,
        COUNT_NONZERO=count_nonzero,
        WIDTH=WIDTH,
        MAX_ACTIVE=max_active,
        BLOCK_OUTPUTS=16,
        BLOCK_ACTIVE=4096,
        num_warps=8,
    )
    return output, nonzero if count_nonzero else None
