"""Export the five final Wide models as portable inference-only packages."""

from __future__ import annotations

import argparse
import base64
import gc
import json
from pathlib import Path
import pickle
import shutil
import sys
import textwrap

import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nanochat.soe_release import FORMAT, MASK_ENCODING, load_release, pack_expert_masks
from nanochat.wide_model import (
    CONTEXT,
    EXPERTS,
    HEADS,
    HEAD_DIM,
    HIDDEN,
    LAYERS,
    VOCAB_SIZE,
    WIDTH,
    wide_model_config,
)


REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
DEFAULT_OUTPUT = WORKSPACE / "wide-model-releases"
DEFAULT_TOKENIZER = WORKSPACE / "fineweb-followup/base/tokenizer"
DEFAULT_COMPARISON = WORKSPACE / "wide-cloud-results/comparison.json"
CHECKPOINTS = {
    "dense": WORKSPACE / "wide-cloud-results/dense/dense.pt",
    "soe15": WORKSPACE / "wide-cloud-results/soe15/soe15.pt",
    "soe": WORKSPACE / "wide-cloud-results/soe/soe.pt",
    "soe35": WORKSPACE / "wide-cloud-results/soe35/soe35.pt",
    "static25": WORKSPACE / "wide-cloud-results/static25/static25.pt",
}
DIRECTORIES = {
    "dense": "dense",
    "soe15": "learned15",
    "soe": "learned25",
    "soe35": "learned35",
    "static25": "static25",
}
RUNTIME_FILES = (
    "__init__.py",
    "wide_model.py",
    "wide_decode.py",
    "wide_kernel.py",
    "soe_release.py",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--arm", action="append", choices=tuple(CHECKPOINTS), help="export a subset; repeat as needed")
    parser.add_argument("--verify", action="store_true", help="compare every exported tensor and run a model smoke test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args(argv)


def _checkpoint_state(path: Path, arm: str):
    payload = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if payload.get("arm") != arm or int(payload.get("update", -1)) != 16512:
        raise ValueError(f"{path} is not the selected update-16512 {arm} checkpoint")
    state = {name.removeprefix("_orig_mod."): tensor for name, tensor in payload["model"].items()}
    return payload, state


def _inference_tensors(state: dict[str, torch.Tensor], arm: str) -> dict[str, torch.Tensor]:
    config = wide_model_config(arm)
    exported = {}
    for name, tensor in state.items():
        if name.endswith(".scores"):
            continue
        dtype = torch.float32 if name.endswith(".router.weight") else torch.bfloat16
        exported[name] = tensor.detach().to(device="cpu", dtype=dtype).contiguous()
    if config.expert:
        for layer in range(LAYERS):
            scores = state[f"blocks.{layer}.scores"].detach().float()
            selected = scores.argsort(dim=1, descending=True, stable=True)[:, : config.expert_width]
            masks = torch.zeros_like(scores, dtype=torch.bool)
            masks.scatter_(1, selected, True)
            exported[f"blocks.{layer}.expert_mask_bits"] = pack_expert_masks(masks).cpu().contiguous()
    return exported


def _release_config(arm: str, update: int, metrics: dict) -> dict:
    arm_config = wide_model_config(arm)
    return {
        "architectures": ["WideModel"],
        "model_type": "nanochat-wide-soe",
        "runtime_entrypoint": "nanochat.soe_release:load_release",
        "release_format": FORMAT,
        "variant": arm,
        "source_update": update,
        "torch_dtype": "bfloat16",
        "vocab_size": VOCAB_SIZE,
        "hidden_size": WIDTH,
        "intermediate_size": HIDDEN,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "head_dim": HEAD_DIM,
        "max_position_embeddings": CONTEXT,
        "activation_function": "relu",
        "tie_word_embeddings": True,
        "bias": False,
        "soe": {
            "enabled": arm_config.expert,
            "num_experts": EXPERTS if arm_config.expert else 0,
            "top_k": 2 if arm_config.expert else 0,
            "expert_width": arm_config.expert_width,
            "density_per_expert": arm_config.density,
            "static_membership_during_training": arm_config.static_masks,
            "combination": "boolean_union",
            "overlap_contribution": "once",
            "mask_encoding": MASK_ENCODING,
            "mask_tensor_pattern": "blocks.{layer}.expert_mask_bits",
            "router_score_dtype": "float32",
            "router_tie_break": "lowest_expert_id",
            "router_output_scaling": "none",
            "logical_axes": {
                "up_weight": "[intermediate,hidden]",
                "down_weight": "[hidden,intermediate]",
            },
        },
        "evaluation": {
            "mean_nll": metrics["mean_nll"],
            "perplexity": metrics["perplexity"],
            "qa_items": metrics["qa_items"],
            "qa_normalized_accuracy": metrics["qa_normalized_accuracy"],
            "sparse_over_dense_decode_ratio": metrics.get("sparse_over_dense_decode_ratio"),
            "speed_device": metrics.get("speed_device"),
        },
    }


def _export_tokenizer(source: Path, destination: Path) -> None:
    with (source / "tokenizer.pkl").open("rb") as handle:
        encoding = pickle.load(handle)
    with (destination / "tokenizer.tiktoken").open("wb") as handle:
        for token, rank in sorted(encoding._mergeable_ranks.items(), key=lambda item: item[1]):
            handle.write(base64.b64encode(token) + b" " + str(rank).encode() + b"\n")
    config = {
        "format": "tiktoken-bpe-v1",
        "name": "nanochat-fineweb-edu-32768",
        "pattern": encoding._pat_str,
        "special_tokens": encoding._special_tokens,
        "bos_token": "<|bos|>",
        "vocab_size": encoding.n_vocab,
    }
    (destination / "tokenizer_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def _model_card(arm: str, config: dict) -> str:
    soe = config["soe"]
    evaluation = config["evaluation"]
    title = {
        "dense": "Wide dense baseline",
        "soe15": "Wide SoE learned 15%",
        "soe": "Wide SoE learned 25%",
        "soe35": "Wide SoE learned 35%",
        "static25": "Wide SoE static 25%",
    }[arm]
    filter_text = (
        f"Each layer has {soe['num_experts']} frozen expert filters with {soe['expert_width']} of "
        f"{HIDDEN} channels per filter. The FP32 router selects two filters per token and activates their Boolean union."
        if soe["enabled"]
        else "This is the matched dense baseline and contains no expert filters."
    )
    speed = evaluation["sparse_over_dense_decode_ratio"]
    speed_text = (
        "Measured sparse-over-dense decode ratios were "
        + ", ".join(f"{context}: {ratio:.3f}x" for context, ratio in speed.items())
        + f" on {evaluation['speed_device']}."
        if speed
        else "Decode speed is the dense reference for the matched SoE releases."
    )
    decoder_text = (
        "`bundle.decoder(sparse=True)` activates the selective provider on supported Triton devices."
        if soe["enabled"]
        else "`bundle.decoder()` provides the same cached dense execution path used by the paired speed tests."
    )
    return textwrap.dedent(
        f"""\
        # {title}

        This is an inference-only release of the update-16,512 model from the matched Wide SoE experiment.
        {filter_text}

        ## Contents

        - `model.safetensors`: BF16 backbone weights, FP32 routers, and portable bit-packed filters.
        - `config.json`: architecture, filter semantics, and final evaluation summary.
        - `tokenizer.tiktoken` and `tokenizer_config.json`: safe tokenizer representation without pickle.
        - `nanochat/`: reference model and the measured Triton batch-one decode provider.

        Training optimizer state and trainable mask scores are deliberately excluded.

        ## Load

        ```python
        import torch

        from nanochat.soe_release import load_release

        bundle = load_release(".", device="cuda")
        tokens = bundle.tokenizer.encode("The meaning of life is", prepend_bos=True)
        with torch.inference_mode():
            logits = bundle.model(torch.tensor([tokens], device="cuda"))
        ```

        `bundle.model` is the portable dense reference. {decoder_text}

        ## Results

        Mean held-out NLL: {evaluation['mean_nll']:.6f}. Perplexity: {evaluation['perplexity']:.3f}.
        Normalized QA accuracy: {json.dumps(evaluation['qa_normalized_accuracy'], sort_keys=True)}.
        {speed_text}

        The speed measurements cover batch-one autoregressive decode. Multi-token expert prefill uses dense masked projections. The current Triton provider is specialized for this architecture. Other serving systems should treat the masks and router semantics as the portable model contract and derive their own physical layout.

        ## Training data and license

        The model was trained on the pinned FineWeb-Edu replay documented by the project. FineWeb-Edu is released under ODC-By 1.0 and is also subject to Common Crawl's Terms of Use. The included nanochat-derived code is MIT licensed. See `LICENSE` and `NOTICE`.
        """
    )


def _copy_runtime(destination: Path) -> None:
    package = destination / "nanochat"
    package.mkdir()
    for name in RUNTIME_FILES:
        shutil.copy2(REPO / "nanochat" / name, package / name)
    shutil.copy2(REPO / "LICENSE", destination / "LICENSE")
    (destination / "requirements.txt").write_text(
        "torch==2.9.1\nsafetensors==0.7.0\ntiktoken==0.11.0\n",
        encoding="utf-8",
    )
    (destination / "requirements-gpu.txt").write_text(
        "-r requirements.txt\ntriton==3.5.1\n",
        encoding="utf-8",
    )
    (destination / "NOTICE").write_text(
        "Nanochat-derived code is distributed under the included MIT license.\n"
        "Training data: FineWeb-Edu, ODC-By 1.0, subject to Common Crawl Terms of Use.\n"
        "FineWeb-Edu: https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu\n",
        encoding="utf-8",
    )


def _verify(destination: Path, source_path: Path, arm: str, tokenizer_source: Path, device: str) -> dict:
    payload, source = _checkpoint_state(source_path, arm)
    released = load_file(destination / "model.safetensors", device="cpu")
    expected = _inference_tensors(source, arm)
    if set(released) != set(expected):
        raise AssertionError("released tensor names do not match the inference tensor set")
    for name in expected:
        if not torch.equal(released[name], expected[name]):
            raise AssertionError(f"released tensor differs from source: {name}")
    for name in RUNTIME_FILES:
        if (destination / "nanochat" / name).read_bytes() != (REPO / "nanochat" / name).read_bytes():
            raise AssertionError(f"released runtime file differs from source: {name}")
    del released, expected, source, payload
    gc.collect()

    with (tokenizer_source / "tokenizer.pkl").open("rb") as handle:
        source_encoding = pickle.load(handle)
    bundle = load_release(destination, device=device)
    samples = ("The meaning of life is", "2 + 2 = 4", "naïve café — 東京")
    for text in samples:
        if bundle.tokenizer.encode(text) != source_encoding.encode_ordinary(text):
            raise AssertionError("released tokenizer differs from the source tokenizer")

    ids = torch.tensor(
        [[bundle.tokenizer.bos_token_id, *bundle.tokenizer.encode("Portable expert filters")]],
        device=device,
    )
    with torch.inference_mode():
        native = bundle.model(ids)
        if not torch.isfinite(native).all():
            raise AssertionError("released model produced non-finite logits")
        smoke = {
            "logit_shape": list(native.shape),
            "finite": True,
            "native_dense_reference_max_abs": 0.0,
            "native_dense_reference_argmax_disagreements": 0,
        }
        if wide_model_config(arm).expert:
            decoder = bundle.decoder(sparse=True, max_seq_len=ids.shape[1] + 1)
            dense_reference = decoder.forward(ids, sparse=False)
            sparse = decoder.forward(ids, sparse=True)
            native_delta = (native.float() - dense_reference.float()).abs()
            sparse_delta = (dense_reference.float() - sparse.float()).abs()
            smoke.update(
                {
                    "native_dense_reference_max_abs": native_delta.max().item(),
                    "native_dense_reference_argmax_disagreements": int(
                        (native.argmax(-1) != dense_reference.argmax(-1)).sum().item()
                    ),
                    "sparse_dense_reference_max_abs": sparse_delta.max().item(),
                    "sparse_dense_reference_argmax_disagreements": int(
                        (sparse.argmax(-1) != dense_reference.argmax(-1)).sum().item()
                    ),
                }
            )
            if smoke["native_dense_reference_max_abs"] != 0 or smoke["native_dense_reference_argmax_disagreements"]:
                raise AssertionError("released native and dense-reference paths disagree")
            if not torch.isfinite(sparse).all():
                raise AssertionError("released sparse path produced non-finite logits")
            dense_cache = decoder.new_cache(1, ids.shape[1] + 1)
            sparse_cache = decoder.new_cache(1, ids.shape[1] + 1)
            decoder.prefill(ids, dense_cache, sparse=False)
            decoder.prefill(ids, sparse_cache, sparse=True)
            next_id = torch.tensor(
                [[bundle.tokenizer.encode(" next")[0]]],
                device=device,
            )
            dense_step = decoder.step(next_id, dense_cache, sparse=False)
            sparse_step = decoder.step(next_id, sparse_cache, sparse=True)
            if not torch.isfinite(sparse_step).all():
                raise AssertionError("released selective decode step produced non-finite logits")
            step_delta = (dense_step.float() - sparse_step.float()).abs()
            smoke.update(
                {
                    "selective_step_backend": "triton" if torch.device(device).type == "cuda" else "indexed_reference",
                    "selective_step_max_abs": step_delta.max().item(),
                    "selective_step_argmax_disagreements": int(
                        (dense_step.argmax(-1) != sparse_step.argmax(-1)).sum().item()
                    ),
                }
            )
    del bundle
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "source_update": 16512,
        "all_inference_tensors_exact": True,
        "all_expert_masks_exact": True,
        "runtime_files_exact": True,
        "tokenizer_samples_exact": len(samples),
        "device": device,
        "smoke": smoke,
    }


def export_arm(arm: str, output: Path, tokenizer: Path, comparison: dict, verify: bool, device: str) -> dict:
    source_path = CHECKPOINTS[arm]
    payload, state = _checkpoint_state(source_path, arm)
    destination = output / DIRECTORIES[arm]
    staging = output / f".{DIRECTORIES[arm]}.tmp"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)

    tensors = _inference_tensors(state, arm)
    save_file(
        tensors,
        staging / "model.safetensors",
        metadata={"format": "pt", "release_format": FORMAT, "variant": arm, "source_update": str(payload["update"])},
    )
    config = _release_config(arm, int(payload["update"]), comparison["arms"][arm])
    (staging / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    _export_tokenizer(tokenizer, staging)
    _copy_runtime(staging)
    (staging / "README.md").write_text(_model_card(arm, config), encoding="utf-8")
    del tensors, state, payload
    gc.collect()

    verification = _verify(staging, source_path, arm, tokenizer, device) if verify else None
    if verification is not None:
        (staging / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    if destination.exists():
        shutil.rmtree(destination)
    staging.replace(destination)
    return {
        "arm": arm,
        "path": DIRECTORIES[arm],
        "model_bytes": (destination / "model.safetensors").stat().st_size,
        "verified": verification is not None,
    }


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    tokenizer = args.tokenizer.resolve()
    comparison_path = args.comparison.resolve()
    output.mkdir(parents=True, exist_ok=True)
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    arms = args.arm or list(CHECKPOINTS)
    results = [export_arm(arm, output, tokenizer, comparison, args.verify, args.device) for arm in arms]
    (output / "release-index.json").write_text(
        json.dumps({"release_format": FORMAT, "models": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "complete", "output": str(output), "models": results}))


if __name__ == "__main__":
    main()
