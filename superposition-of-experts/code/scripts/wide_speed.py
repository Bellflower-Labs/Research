"""Validate and benchmark the cached decoder for the paired wide models."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from nanochat.tokenizer import RustBPETokenizer
from nanochat.wide_decode import (
    CUDAGraphDecode,
    DecodeDiagnostics,
    SparseDecoder,
    load_wide_checkpoint,
    prepare_inference_model,
)
from nanochat.wide_model import ARM_CONFIGS, WideModel, make_wide_model


CONTEXTS = (128, 512, 1024)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="result directory containing the selected arm checkpoint")
    parser.add_argument(
        "--arm",
        choices=tuple(name for name, config in ARM_CONFIGS.items() if config.expert),
        default="soe",
        help="routed arm to compare with dense",
    )
    parser.add_argument("--data-root", type=Path, help="directory containing the held-out shard and tokenizer")
    parser.add_argument("--dense-root", type=Path, help="result directory containing the unrouted control checkpoint; defaults to --root")
    parser.add_argument("--preflight", action="store_true", help="run the untrained, shortened engineering check")
    return parser.parse_args()


def common_tensor_check(dense: WideModel, soe: WideModel) -> dict[str, float | int]:
    dense_state = dense.state_dict()
    soe_state = soe.state_dict()
    names = sorted(set(dense_state) & set(soe_state))
    mismatched = [name for name in names if not torch.equal(dense_state[name], soe_state[name])]
    if mismatched:
        raise AssertionError(f"common initialization differs for {mismatched[:3]}")
    return {"tensor_count": len(names), "mismatched": 0}


def build_models(root: Path, dense_root: Path, arm: str, preflight: bool) -> tuple[WideModel, WideModel, dict]:
    dense_arm = "looped" if arm == "looped-static25" else "dense"
    if preflight:
        torch.manual_seed(171)
        dense = make_wide_model(dense_arm)
        torch.manual_seed(171)
        soe = make_wide_model(arm)
        metadata = {
            "source": "untrained_initialization",
            "arm": arm,
            "dense_update": 0,
            "routed_update": 0,
            "common_initialization": common_tensor_check(dense, soe),
        }
        prepare_inference_model(dense)
        prepare_inference_model(soe)
        return dense, soe, metadata

    dense_path = dense_root / f"{dense_arm}.pt"
    routed_path = root / f"{arm}.pt"
    dense, dense_checkpoint = load_wide_checkpoint(dense_path, arm=dense_arm)
    soe, soe_checkpoint = load_wide_checkpoint(routed_path, arm=arm)
    return dense, soe, {
        "source": "trained_checkpoints",
        "arm": arm,
        "dense_checkpoint": str(dense_path),
        "routed_checkpoint": str(routed_path),
        "dense_update": int(dense_checkpoint["update"]),
        "routed_update": int(soe_checkpoint["update"]),
    }


def load_streams(root: Path, per_context: int, decode_tokens: int) -> tuple[dict[int, list[torch.Tensor]], dict]:
    tokenizer_path = root / "fineweb-followup" / "base" / "tokenizer"
    parquet_path = root / "fineweb-followup" / "base" / "base_data" / "shard_00239.parquet"
    tokenizer = RustBPETokenizer.from_directory(tokenizer_path)
    parquet = pq.ParquetFile(parquet_path)
    streams: dict[int, list[torch.Tensor]] = {context: [] for context in CONTEXTS}
    seen: set[str] = set()
    rows_scanned = 0
    distinct_scanned = 0
    development_scanned = 0
    for row_group in range(parquet.num_row_groups):
        for text in parquet.read_row_group(row_group, columns=["text"])["text"].to_pylist():
            rows_scanned += 1
            if text in seen:
                continue
            seen.add(text)
            distinct_scanned += 1
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            if int.from_bytes(digest[:8], "big") % 10:
                continue
            development_scanned += 1
            ids = tokenizer.encode(text)
            for context in CONTEXTS:
                if len(streams[context]) < per_context and len(ids) >= context + decode_tokens:
                    streams[context].append(torch.tensor(ids[: context + decode_tokens], dtype=torch.long))
            if all(len(items) == per_context for items in streams.values()):
                return streams, {
                    "parquet": str(parquet_path),
                    "tokenizer": str(tokenizer_path / "tokenizer.pkl"),
                    "split": "first eight SHA-256 bytes as big-endian integer modulo 10 equals zero",
                    "duplicates": "first occurrence retained and exact copies excluded",
                    "rows_scanned": rows_scanned,
                    "distinct_texts_scanned": distinct_scanned,
                    "development_texts_scanned": development_scanned,
                    "selected_per_context": per_context,
                    "decode_tokens": decode_tokens,
                }
    counts = {context: len(items) for context, items in streams.items()}
    raise RuntimeError(f"not enough qualifying development texts: {counts}")


def tensor_difference(left: torch.Tensor, right: torch.Tensor) -> dict[str, float | int]:
    delta = (left.float() - right.float()).abs()
    return {
        "max_abs": delta.max().item(),
        "mean_abs": delta.mean().item(),
        "argmax_disagreements": int((left.argmax(-1) != right.argmax(-1)).sum().item()),
        "positions": int(left.shape[0] * left.shape[1]),
    }


def trace_route_differences(left: DecodeDiagnostics, right: DecodeDiagnostics) -> dict:
    disagreements = []
    near_ties = []
    for layer, (left_route, right_route) in enumerate(zip(left.routes, right.routes)):
        changed = (left_route.sort(-1).values != right_route.sort(-1).values).any(-1)
        count = int(changed.sum().item())
        disagreements.append(count)
        if count:
            margins = torch.minimum(left.router_margins[layer][..., 1], right.router_margins[layer][..., 1])
            near_ties.extend(margins[changed].float().cpu().tolist())
    return {
        "per_layer": disagreements,
        "total": sum(disagreements),
        "changed_route_second_vs_third_margin_min": min(near_ties) if near_ties else None,
        "changed_route_second_vs_third_margin_max": max(near_ties) if near_ties else None,
    }


@torch.inference_mode()
def parity_checks(decoder: SparseDecoder, tokens: torch.Tensor, max_seq_len: int) -> dict:
    ids = tokens[:24].cuda().reshape(1, -1)
    continuation = tokens[24:32].cuda().reshape(1, -1)

    dense_logits, dense_trace = decoder.forward(ids, sparse=False, return_diagnostics=True)
    sparse_logits, sparse_trace = decoder.forward(ids, sparse=True, return_diagnostics=True)
    native_logits = decoder.model(ids)
    full_difference = tensor_difference(dense_logits, sparse_logits)
    native_difference = tensor_difference(native_logits, dense_logits)
    native_route_disagreements = int(
        sum(
            (native.sort(-1).values != decoded.sort(-1).values).any(-1).sum().item()
            for native, decoded in zip(decoder.model.last_pairs, dense_trace.routes)
        )
    )
    full_routes = trace_route_differences(dense_trace, sparse_trace)
    routing_activity = []
    fused_router_disagreements = []
    fused_router_margins = []
    for layer in range(len(sparse_trace.routes)):
        eligible = sparse_trace.eligible_widths[layer].float()
        active = sparse_trace.post_relu_nonzero[layer].float()
        routing_activity.append(
            {
                "layer": layer,
                "eligible_width_mean": eligible.mean().item(),
                "eligible_width_min": int(eligible.min().item()),
                "eligible_width_max": int(eligible.max().item()),
                "post_relu_nonzero_mean": active.mean().item(),
                "post_relu_nonzero_min": int(active.min().item()),
                "post_relu_nonzero_max": int(active.max().item()),
            }
        )
        _, fused_pairs, _ = decoder._routes(
            decoder.blocks[layer], dense_trace.mlp_inputs[layer], diagnostics=False
        )
        reference_pairs = dense_trace.routes[layer].sort(-1).values
        left, right = reference_pairs.unbind(-1)
        reference_pair_ids = left * (2 * 16 - left - 1) // 2 + right - left - 1
        changed = fused_pairs != reference_pair_ids
        fused_router_disagreements.append(int(changed.sum().item()))
        if changed.any():
            fused_router_margins.extend(dense_trace.router_margins[layer][..., 1][changed].float().cpu().tolist())
    layer_differences = [
        tensor_difference(dense_layer, sparse_layer)
        for dense_layer, sparse_layer in zip(dense_trace.layer_outputs, sparse_trace.layer_outputs)
    ]
    same_input_pair_math = []
    with decoder._autocast():
        for layer, (block, z) in enumerate(zip(decoder.blocks, dense_trace.mlp_inputs)):
            _, pair_ids, _ = decoder._routes(block, z, diagnostics=False)
            dense_mlp, _ = decoder._dense_masked_mlp(block, z, layer, pair_ids, diagnostics=False)
            sparse_mlp, _ = decoder._sparse_mlp(block, z, layer, pair_ids, diagnostics=False)
            same_input_pair_math.append(tensor_difference(dense_mlp, sparse_mlp))

    dense_cache = decoder.new_cache(1, 64)
    sparse_cache = decoder.new_cache(1, 64)
    dense_prefill = decoder.prefill(ids, dense_cache, sparse=False)
    sparse_prefill = decoder.prefill(ids, sparse_cache, sparse=True)
    prefill_difference = tensor_difference(dense_prefill, sparse_prefill)

    dense_ll = []
    sparse_ll = []
    dense_cached_outputs = []
    sparse_cached_outputs = []
    dense_next = dense_prefill[:, -1]
    sparse_next = sparse_prefill[:, -1]
    for token in continuation.unbind(dim=1):
        dense_ll.append(F.log_softmax(dense_next.float(), -1).gather(1, token[:, None]))
        sparse_ll.append(F.log_softmax(sparse_next.float(), -1).gather(1, token[:, None]))
        dense_next = decoder.step(token[:, None], dense_cache, sparse=False)[:, -1]
        sparse_next = decoder.step(token[:, None], sparse_cache, sparse=True)[:, -1]
        dense_cached_outputs.append(dense_next[:, None])
        sparse_cached_outputs.append(sparse_next[:, None])
    cached_difference = tensor_difference(torch.cat(dense_cached_outputs, 1), torch.cat(sparse_cached_outputs, 1))
    dense_ll_sum = torch.cat(dense_ll).double().sum().item()
    sparse_ll_sum = torch.cat(sparse_ll).double().sum().item()

    full_extended = decoder.forward(torch.cat((ids, continuation), dim=1), sparse=True)
    full_tail = full_extended[:, ids.shape[1] :]
    cache_vs_full = tensor_difference(torch.cat(sparse_cached_outputs, 1), full_tail)

    runner = CUDAGraphDecode(decoder, max_seq_len, sparse=True)
    runner.reset()
    runner.prefill(ids)
    graph_outputs = []
    for token in continuation.unbind(dim=1):
        graph_outputs.append(runner.step(token[:, None]).clone())
    torch.cuda.synchronize()
    graph_vs_eager = tensor_difference(torch.cat(graph_outputs, 1), torch.cat(sparse_cached_outputs, 1))

    checks = {
        "native_wide_model_vs_dense_masked_decoder": {
            **native_difference,
            "route_disagreements": native_route_disagreements,
        },
        "dense_masked_vs_exact_sparse_full": full_difference,
        "dense_masked_vs_exact_sparse_layer_outputs": layer_differences,
        "same_input_same_pair_layer_mlp": same_input_pair_math,
        "dense_masked_vs_deployment_prefill": prefill_difference,
        "dense_masked_vs_exact_sparse_cached": cached_difference,
        "deployment_sparse_cached_vs_exact_sparse_full": cache_vs_full,
        "padded_cuda_graph_vs_exact_sparse_cached": graph_vs_eager,
        "route_differences": full_routes,
        "fused_router_vs_torch_reference": {
            "per_layer_pair_disagreements": fused_router_disagreements,
            "total_pair_disagreements": sum(fused_router_disagreements),
            "reference_second_vs_third_margin_min": min(fused_router_margins) if fused_router_margins else None,
            "reference_second_vs_third_margin_max": max(fused_router_margins) if fused_router_margins else None,
        },
        "routing_activity": routing_activity,
        "continuation_log_likelihood": {
            "dense_masked": dense_ll_sum,
            "exact_sparse": sparse_ll_sum,
            "absolute_difference": abs(dense_ll_sum - sparse_ll_sum),
        },
        "cuda_graph_full_setup_ms": runner.setup_ms,
        "cuda_graph_capture_only_ms": runner.capture_ms,
    }
    comparisons = [
        native_difference,
        full_difference,
        prefill_difference,
        cached_difference,
        cache_vs_full,
        graph_vs_eager,
        *layer_differences,
        *same_input_pair_math,
    ]
    if any(not math.isfinite(item["max_abs"]) for item in comparisons):
        raise AssertionError("non-finite parity result")
    return checks


def event_elapsed(operation) -> tuple[object, float]:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = operation()
    end.record()
    end.synchronize()
    return result, start.elapsed_time(end)


@torch.inference_mode()
def run_request(runner: CUDAGraphDecode, stream: torch.Tensor, context: int) -> dict[str, float]:
    runner.reset()
    ids = stream.cuda(non_blocking=False)
    prefix = ids[:context].reshape(1, -1)
    continuation = ids[context:].reshape(-1)
    _, prefill_ms = event_elapsed(lambda: runner.prefill(prefix))

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for token in continuation:
        runner.step(token.reshape(1, 1))
    end.record()
    end.synchronize()
    return {
        "prefill_ms": prefill_ms,
        "decode_ms_per_token": start.elapsed_time(end) / len(continuation),
    }


@torch.inference_mode()
def profile_mlp(decoder: SparseDecoder, stream: torch.Tensor, context: int, *, sparse: bool) -> float:
    ids = stream.cuda(non_blocking=False)
    cache = decoder.new_cache(1, context + 1)
    decoder.prefill(ids[:context].reshape(1, -1), cache, sparse=sparse)
    _, trace = decoder.forward(
        ids[context].reshape(1, 1),
        cache,
        sparse=sparse,
        return_diagnostics=True,
    )

    def operation() -> None:
        with decoder._autocast():
            for layer, (block, z) in enumerate(zip(decoder.blocks, trace.mlp_inputs)):
                if decoder.expert:
                    _, pair_ids, _ = decoder._routes(block, z, diagnostics=False)
                    decoder._padded_sparse_mlp(block, z, layer, pair_ids, diagnostics=False)
                else:
                    block.down(F.relu(block.up(z)))

    operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        operation()
    torch.cuda.synchronize()
    _, elapsed_ms = event_elapsed(graph.replay)
    return elapsed_ms


def upper_paired_ratio(dense: list[float], sparse: list[float]) -> float:
    ratios = np.asarray(sparse) / np.asarray(dense)
    rng = np.random.default_rng(42)
    n = len(ratios)
    draws = rng.integers(0, n, size=(10_000, n))
    return float(np.quantile(ratios[draws].mean(axis=1), 0.95))


def summarize_backend(rows: list[dict[str, float]], generation_decode_steps: int) -> dict[str, float]:
    prefill = [row["prefill_ms"] for row in rows]
    decode = [row["decode_ms_per_token"] for row in rows]
    return {
        "prefill_ms_mean": statistics.mean(prefill),
        "prefill_ms_median": statistics.median(prefill),
        "decode_ms_per_token_mean": statistics.mean(decode),
        "decode_ms_per_token_median": statistics.median(decode),
        "warm_generation_equivalent_ms": statistics.mean(prefill)
        + generation_decode_steps * statistics.mean(decode),
    }


@torch.inference_mode()
def benchmark(
    dense_decoder: SparseDecoder,
    sparse_decoder: SparseDecoder,
    streams: dict[int, list[torch.Tensor]],
    decode_tokens: int,
) -> dict:
    torch.cuda.reset_peak_memory_stats()

    results = {}
    for context in CONTEXTS:
        max_seq_len = context + decode_tokens
        dense_runner = CUDAGraphDecode(dense_decoder, max_seq_len, sparse=False)
        dense_setup_allocated = torch.cuda.memory_allocated()
        sparse_runner = CUDAGraphDecode(sparse_decoder, max_seq_len, sparse=True)
        sparse_setup_allocated = torch.cuda.memory_allocated()
        per_document = []
        for stream in streams[context]:
            repeats = {"dense": [], "sparse": []}
            for order in (("dense", "sparse"), ("sparse", "dense")):
                for name in order:
                    runner = dense_runner if name == "dense" else sparse_runner
                    repeats[name].append(run_request(runner, stream, context))
            per_document.append(
                {
                    name: {
                        key: statistics.mean(repeat[key] for repeat in rows)
                        for key in ("prefill_ms", "decode_ms_per_token")
                    }
                    for name, rows in repeats.items()
                }
            )
            per_document[-1]["dense"]["mlp_ms_per_token"] = profile_mlp(
                dense_decoder, stream, context, sparse=False
            )
            per_document[-1]["sparse"]["mlp_ms_per_token"] = profile_mlp(
                sparse_decoder, stream, context, sparse=True
            )
        generation_steps = max(decode_tokens - 1, 0)
        dense_rows = [row["dense"] for row in per_document]
        sparse_rows = [row["sparse"] for row in per_document]
        dense_summary = summarize_backend(dense_rows, generation_steps)
        sparse_summary = summarize_backend(sparse_rows, generation_steps)
        dense_summary["twelve_mlps_ms_per_token_mean"] = statistics.mean(
            row["mlp_ms_per_token"] for row in dense_rows
        )
        sparse_summary["twelve_mlps_ms_per_token_mean"] = statistics.mean(
            row["mlp_ms_per_token"] for row in sparse_rows
        )
        dense_summary["twelve_mlps_metric_status"] = "valid CUDA graph replay"
        sparse_summary["twelve_mlps_metric_status"] = (
            "valid CUDA graph replay including FP32 routing and packed-index selection"
        )
        dense_decode = [row["decode_ms_per_token"] for row in dense_rows]
        sparse_decode = [row["decode_ms_per_token"] for row in sparse_rows]
        dense_warm = dense_summary["warm_generation_equivalent_ms"]
        sparse_warm = sparse_summary["warm_generation_equivalent_ms"]
        setup_difference = sparse_runner.setup_ms - dense_runner.setup_ms
        warm_savings = dense_warm - sparse_warm
        break_even = None if warm_savings <= 0 else max(1, math.ceil(max(setup_difference, 0) / warm_savings))
        results[str(context)] = {
            "documents": len(per_document),
            "forced_decode_tokens": decode_tokens,
            "alternating_repeats_per_document": 2,
            "mlp_profile_tokens_per_document": 1,
            "dense": dense_summary,
            "sparse": sparse_summary,
            "sparse_over_dense_decode_ratio_mean": statistics.mean(
                sparse / dense for sparse, dense in zip(sparse_decode, dense_decode)
            ),
            "sparse_over_dense_decode_ratio_upper_one_sided_95": upper_paired_ratio(dense_decode, sparse_decode),
            "cold_generation_equivalent_ms": {
                "dense": dense_runner.setup_ms + dense_warm,
                "sparse": sparse_runner.setup_ms + sparse_warm,
            },
            "requests_to_amortize_extra_sparse_graph_setup": break_even,
            "cuda_graph": {
                "dense_full_setup_ms": dense_runner.setup_ms,
                "sparse_full_setup_ms": sparse_runner.setup_ms,
                "dense_capture_only_ms": dense_runner.capture_ms,
                "sparse_capture_only_ms": sparse_runner.capture_ms,
                "dense_session_allocated_bytes": dense_setup_allocated,
                "both_sessions_allocated_bytes": sparse_setup_allocated,
            },
        }
        del dense_runner, sparse_runner
        torch.cuda.empty_cache()
    return {
        "contexts": results,
        "cuda_graph": {
            "treatment": "one reusable context-sized graph per arm and context; static full-length KV attention in both arms",
        },
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "device_total_bytes": torch.cuda.get_device_properties(0).total_memory,
    }


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    dense_root = (args.dense_root or root).resolve()
    if not torch.cuda.is_available():
        raise RuntimeError("wide speed measurement requires CUDA")
    per_context = 2 if args.preflight else 16
    decode_tokens = 8 if args.preflight else 128
    output_path = root / ("speed-preflight.json" if args.preflight else "speed-final.json")

    started = time.time()
    streams, data = load_streams((args.data_root or dense_root.parent).resolve(), per_context, decode_tokens)
    dense, soe, checkpoints = build_models(root, dense_root, args.arm, args.preflight)
    dense_decoder = SparseDecoder(dense, sparse=False, max_seq_len=max(CONTEXTS) + decode_tokens)
    sparse_decoder = SparseDecoder(soe, sparse=True, max_seq_len=max(CONTEXTS) + decode_tokens)
    parity = parity_checks(sparse_decoder, streams[128][0], max(CONTEXTS) + decode_tokens)
    timings = benchmark(dense_decoder, sparse_decoder, streams, decode_tokens)

    result = {
        "status": "complete",
        "mode": "preflight" if args.preflight else "final",
        "arm": args.arm,
        "started_unix": started,
        "elapsed_seconds": time.time() - started,
        "device": torch.cuda.get_device_name(),
        "torch_version": torch.__version__,
        "checkpoints": checkpoints,
        "coverage": {
            "contexts": list(CONTEXTS),
            "documents_per_context": per_context,
            "forced_tokens_per_document": decode_tokens,
            "full_plan_documents_per_context": 16,
            "full_plan_forced_tokens_per_document": 128,
            "preflight_is_shortened": args.preflight,
        },
        "data": data,
        "sparse_storage": {
            "expert_width": sparse_decoder.model.expert_width,
            "density": sparse_decoder.model.density,
            "static_masks": sparse_decoder.model.static_masks,
            "maximum_union_width": min(
                sparse_decoder.model.blocks[0].scores.shape[1], 2 * sparse_decoder.model.expert_width
            ),
            "packed_index_bytes": sparse_decoder.packed_index_bytes,
            "packed_index_dtype": "int16",
            "padding_width": sparse_decoder.packed_table_width,
            "projection_weight_instances": 1,
            "extra_packed_weight_copies": 0,
            "down_weight_layout": "one contiguous BF16 [8192,512] tensor per layer",
            "conversion": "original [512,8192] is replaced; transpose has a transient one-layer allocation",
            "padding_work": "the per-arm Triton grid masks padding and does not load padded projection weights",
            "prefill_backend": "dense-masked for both multi-token timed and graded expert prefills",
            "decode_backend": "Triton active-row and active-column sparse kernel",
        },
        "parity": parity,
        "timing": timings,
    }
    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output_path)
    print(json.dumps({"status": "complete", "output": str(output_path), "elapsed_seconds": result["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
