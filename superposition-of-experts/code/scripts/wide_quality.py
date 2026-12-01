"""Exact held-out NLL and paired multiple-choice evaluation for wide scratch models."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import time
from typing import Iterator, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch

from nanochat.tokenizer import RustBPETokenizer
from nanochat.wide_model import ARM_CONFIGS


TEXT_EXPECTED = {
    "dev": {"documents": 5_273, "distinct_documents": 5_272, "targets": 5_334_614},
    "final": {"documents": 47_975, "distinct_documents": 47_956, "targets": 49_354_172},
}
QA_SPECS = (
    ("ARC-Challenge", "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", 1_172),
    ("OpenBookQA", "allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454", 500),
    ("ARC-Easy", "allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", 2_376),
)
QA_ITEMS = 4_048
QA_CHOICES = 16_188
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 42
SCHEMA_VERSION = 1
ARMS = tuple(ARM_CONFIGS)


@dataclass(frozen=True)
class TextGroup:
    index: int
    digest: str
    text: str
    multiplicity: int
    tokens: tuple[int, ...]


@dataclass(frozen=True)
class ChoiceQuestion:
    task: str
    item_id: str
    gold: int
    choices: tuple[str, ...]
    prefix: tuple[int, ...]
    continuations: tuple[tuple[int, ...], ...]
    conditioned_prefix: tuple[int, ...]
    conditioned_continuations: tuple[tuple[int, ...], ...]
    removed_prefix: tuple[int, ...]
    removed_continuations: tuple[tuple[int, ...], ...]


def split_for_text(text: str) -> str:
    value = int.from_bytes(sha256(text.encode("utf-8")).digest()[:8], "big")
    return "dev" if value % 10 == 0 else "final"


def load_tokenizer(data_root: Path) -> RustBPETokenizer:
    tokenizer_dir = data_root / "fineweb-followup" / "base" / "tokenizer"
    tokenizer_path = tokenizer_dir / "tokenizer.pkl"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(tokenizer_path)
    tokenizer = RustBPETokenizer.from_directory(tokenizer_dir)
    if tokenizer.get_vocab_size() != 32_768:
        raise ValueError(f"unexpected tokenizer vocabulary: {tokenizer.get_vocab_size()}")
    return tokenizer


def _text_group_index(data_root: Path, split: str) -> list[tuple[str, str, int]]:
    shard = data_root / "fineweb-followup" / "base" / "base_data" / "shard_00239.parquet"
    if not shard.is_file():
        raise FileNotFoundError(shard)
    texts = pq.read_table(shard, columns=["text"])["text"].to_pylist()
    counts = Counter(text for text in texts if split_for_text(text) == split)
    expected = TEXT_EXPECTED[split]
    if sum(counts.values()) != expected["documents"] or len(counts) != expected["distinct_documents"]:
        raise ValueError(
            f"{split} text split changed: got {sum(counts.values())} documents and "
            f"{len(counts)} distinct, expected {expected['documents']} and {expected['distinct_documents']}"
        )
    return [(sha256(text.encode("utf-8")).hexdigest(), text, multiplicity) for text, multiplicity in counts.items()]


def iter_text_groups(
    data_root: Path, split: str, tokenizer: RustBPETokenizer | None = None
) -> Iterator[TextGroup]:
    """Yield exact-text groups in first-shard-occurrence order with one leading BOS."""
    if split not in TEXT_EXPECTED:
        raise ValueError(f"unknown split: {split}")
    tokenizer = tokenizer or load_tokenizer(data_root)
    bos = tokenizer.get_bos_token_id()
    for index, (digest, text, multiplicity) in enumerate(_text_group_index(data_root, split)):
        yield TextGroup(index, digest, text, multiplicity, tuple(tokenizer.encode(text, prepend=bos)))


def iter_group_blocks(
    tokens: Sequence[int], block_size: int = 2_048
) -> Iterator[tuple[int, tuple[int, ...], tuple[int, ...]]]:
    """Yield target offset, inputs, and targets while scoring each post-BOS token once."""
    targets = len(tokens) - 1
    for offset in range(0, targets, block_size):
        count = min(block_size, targets - offset)
        yield offset, tuple(tokens[offset : offset + count]), tuple(tokens[offset + 1 : offset + count + 1])


def _autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.inference_mode()
def _score_sequences_model(
    model,
    specifications: Sequence[tuple[Sequence[int], int]],
    batch_tokens: int,
) -> list[float]:
    """Return float64 continuation log likelihoods for sequence and target-start pairs."""
    if not specifications:
        return []
    device = model.emb.weight.device
    order = sorted(range(len(specifications)), key=lambda index: len(specifications[index][0]))
    scores = [0.0] * len(specifications)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        longest = len(specifications[order[cursor]][0]) - 1
        while end < len(order):
            proposed = max(longest, len(specifications[order[end]][0]) - 1)
            if proposed * (end - cursor + 1) > batch_tokens:
                break
            longest = proposed
            end += 1
        selected = order[cursor:end]
        inputs = torch.zeros((len(selected), longest), dtype=torch.long, device=device)
        positions: list[tuple[int, int, int]] = []
        targets: list[int] = []
        sizes: list[int] = []
        for row, index in enumerate(selected):
            sequence, start = specifications[index]
            if not 0 < start < len(sequence):
                raise ValueError("target start must be inside a non-empty continuation")
            input_ids = sequence[:-1]
            inputs[row, : len(input_ids)] = torch.as_tensor(input_ids, device=device)
            count = len(sequence) - start
            positions.extend((row, position, index) for position in range(start - 1, len(sequence) - 1))
            targets.extend(sequence[start:])
            sizes.append(count)
        with _autocast(device):
            hidden = model.hidden(inputs)
        row_ids = torch.tensor([row for row, _, _ in positions], device=device)
        token_positions = torch.tensor([position for _, position, _ in positions], device=device)
        selected_hidden = hidden[row_ids, token_positions]
        target_tensor = torch.tensor(targets, dtype=torch.long, device=device)
        losses = []
        for offset in range(0, len(targets), 512):
            with _autocast(device):
                logits = model.logits_from_hidden(selected_hidden[offset : offset + 512])
            chunk_targets = target_tensor[offset : offset + 512]
            float_logits = logits.float()
            loss = torch.logsumexp(float_logits, dim=-1) - float_logits.gather(
                1, chunk_targets[:, None]
            ).squeeze(1)
            losses.append(loss.double().cpu())
        flat = torch.cat(losses)
        offset = 0
        for index, size in zip(selected, sizes):
            scores[index] = -flat[offset : offset + size].sum().item()
            offset += size
        cursor = end
    return scores


def _load_checkpoint(root: Path, arm: str, device: str):
    from nanochat.wide_decode import load_wide_checkpoint

    checkpoint_path = root / f"{arm}.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    model, checkpoint = load_wide_checkpoint(checkpoint_path, arm=arm, device=device)
    update = checkpoint["update"]
    if not isinstance(update, int):
        raise ValueError(f"checkpoint update is not an integer: {update!r}")
    return model, update, checkpoint_path.resolve()


def _validate_inference_layout(model, device: str) -> None:
    target = torch.device(device)
    backbone_dtype = torch.bfloat16 if target.type == "cuda" else torch.float32
    for name, parameter in model.named_parameters():
        expected = (
            torch.float32
            if name.endswith(".router.weight") or name.endswith(".scores")
            else backbone_dtype
        )
        if parameter.dtype != expected:
            raise TypeError(f"{name} has dtype {parameter.dtype}, expected {expected}")
    for index, block in enumerate(model.blocks):
        expected_shape = tuple(block.up.weight.shape)
        if tuple(block.down.weight.shape) != expected_shape or not block.down.weight.is_contiguous():
            raise ValueError(f"layer {index} down projection must be contiguous with shape {expected_shape}")


def _read_checkpoint_update(path: Path) -> int:
    checkpoint = torch.load(path, map_location="meta")
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("update"), int):
        raise ValueError(f"{path} is not a wide trainer checkpoint")
    return checkpoint["update"]


def _expected_update(split: str, output: Path) -> int | None:
    match = re.search(r"(?:^|-)u(\d{6})(?:-|\.|$)", output.name)
    if match:
        return int(match.group(1))
    return 16_512 if split == "final" else None


def _partial_path(output: Path) -> Path:
    return output.with_name(output.name + ".partial.jsonl")


def _read_partial(path: Path, header: dict) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or json.loads(lines[0]) != header:
        raise ValueError(f"partial evaluation does not match this run: {path}")
    rows = [json.loads(line) for line in lines[1:]]
    indices = [row["index"] for row in rows]
    if len(indices) != len(set(indices)):
        raise ValueError(f"duplicate groups in partial evaluation: {path}")
    return rows


def _score_text(
    model,
    data_root: Path,
    split: str,
    checkpoint_path: Path,
    update: int,
    output: Path,
    batch_tokens: int,
) -> dict:
    tokenizer = load_tokenizer(data_root)
    expected = TEXT_EXPECTED[split]
    header = {
        "kind": "wide-quality-text-partial",
        "schema_version": SCHEMA_VERSION,
        "checkpoint": str(checkpoint_path),
        "update": update,
        "split": split,
        "shard": str(
            (data_root / "fineweb-followup/base/base_data/shard_00239.parquet").resolve()
        ),
        "tokenizer": str(
            data_root / "fineweb-followup/base/tokenizer/tokenizer.pkl"
        ),
        "expected": expected,
    }
    partial = _partial_path(output)
    rows = _read_partial(partial, header)
    completed = {row["index"] for row in rows}
    resumed_targets = sum(row["targets"] for row in rows)
    partial.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if partial.exists() else "w"
    start_time = time.monotonic()
    pending: list[tuple[TextGroup, list[tuple[tuple[int, ...], int]]]] = []
    pending_tokens = 0

    def flush_pending(handle) -> None:
        nonlocal pending, pending_tokens
        if not pending:
            return
        groups_before = len(rows)
        specifications = [specification for _, group_specs in pending for specification in group_specs]
        likelihoods = _score_sequences_model(model, specifications, batch_tokens)
        score_offset = 0
        for group, group_specs in pending:
            log_likelihood = math.fsum(likelihoods[score_offset : score_offset + len(group_specs)])
            score_offset += len(group_specs)
            target_count = len(group.tokens) - 1
            row = {
                "index": group.index,
                "sha256": group.digest,
                "multiplicity": group.multiplicity,
                "targets": target_count * group.multiplicity,
                "nll_sum": -log_likelihood * group.multiplicity,
            }
            rows.append(row)
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        pending = []
        pending_tokens = 0
        if len(rows) // 100 != groups_before // 100:
            elapsed = time.monotonic() - start_time
            targets_done = sum(item["targets"] for item in rows)
            print(
                json.dumps(
                    {
                        "phase": "text",
                        "split": split,
                        "groups": len(rows),
                        "targets": targets_done,
                        "targets_per_second": (targets_done - resumed_targets) / max(elapsed, 1e-9),
                    }
                ),
                flush=True,
            )

    with partial.open(mode, encoding="utf-8") as handle:
        if mode == "w":
            handle.write(json.dumps(header, sort_keys=True) + "\n")
        for group in iter_text_groups(data_root, split, tokenizer):
            if group.index in completed:
                continue
            specifications: list[tuple[tuple[int, ...], int]] = []
            for offset, inputs, targets in iter_group_blocks(group.tokens):
                del offset
                specifications.append((inputs + (targets[-1],), 1))
            pending.append((group, specifications))
            pending_tokens += len(group.tokens) - 1
            if pending_tokens >= batch_tokens * 16:
                flush_pending(handle)
                handle.flush()
        flush_pending(handle)
        handle.flush()
    rows.sort(key=lambda row: row["index"])
    if [row["index"] for row in rows] != list(range(expected["distinct_documents"])):
        raise ValueError("text evaluation did not cover every exact-text group")
    documents = sum(row["multiplicity"] for row in rows)
    targets = sum(row["targets"] for row in rows)
    nll_sum = math.fsum(row["nll_sum"] for row in rows)
    if documents != expected["documents"] or targets != expected["targets"]:
        raise ValueError(
            f"{split} denominator changed: got {documents} documents and {targets} targets, "
            f"expected {expected['documents']} and {expected['targets']}"
        )
    mean_nll = nll_sum / targets
    return {
        "status": "measured",
        "backend": "wide_model_hard_eval_bfloat16_cuda" if model.emb.weight.device.type == "cuda" else "wide_model_hard_eval_bfloat16_host",
        "documents": documents,
        "distinct_document_groups": len(rows),
        "scored_targets": targets,
        "nll_sum": nll_sum,
        "mean_nll": mean_nll,
        "perplexity": math.exp(mean_nll),
        "groups": rows,
    }


def _encode_condition(
    tokenizer: RustBPETokenizer, prompt: str, choices: Sequence[str], *, add_bos: bool
) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    prepend = tokenizer.get_bos_token_id() if add_bos else None
    prefix = tuple(tokenizer.encode(prompt, prepend=prepend))
    continuations = []
    for choice in choices:
        full = tuple(tokenizer.encode(prompt + " " + choice, prepend=prepend))
        if full[: len(prefix)] != prefix or len(full) == len(prefix):
            raise ValueError("answer does not preserve the required prompt-token prefix")
        continuations.append(full[len(prefix) :])
    return prefix, tuple(continuations)


def prepare_questions(data_root: Path, tokenizer: RustBPETokenizer) -> list[ChoiceQuestion]:
    questions = []
    bos = tokenizer.get_bos_token_id()
    for task, _, _, expected in QA_SPECS:
        path = data_root / "k2-horizon" / "data" / f"{task}-test.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = pq.read_table(path).to_pylist()
        if len(rows) != expected:
            raise ValueError(f"{task} has {len(rows)} rows, expected {expected}")
        for row in rows:
            choices = tuple(row["choices"]["text"])
            labels = list(row["choices"]["label"])
            gold = labels.index(row["answerKey"].strip())
            if task == "OpenBookQA":
                prompt = row["question_stem"]
                removed_prefix = (bos,)
                removed_continuations = tuple(
                    tuple(tokenizer.encode(" " + choice)) for choice in choices
                )
            else:
                prompt = "Question: " + row["question"] + "\nAnswer:"
                removed_prefix, removed_continuations = _encode_condition(
                    tokenizer, "Question: \nAnswer:", choices, add_bos=True
                )
            prefix, continuations = _encode_condition(tokenizer, prompt, choices, add_bos=False)
            conditioned_prefix, conditioned_continuations = _encode_condition(
                tokenizer, prompt, choices, add_bos=True
            )
            questions.append(
                ChoiceQuestion(
                    task,
                    str(row["id"]),
                    gold,
                    choices,
                    prefix,
                    continuations,
                    conditioned_prefix,
                    conditioned_continuations,
                    removed_prefix,
                    removed_continuations,
                )
            )
    if len(questions) != QA_ITEMS or sum(len(question.choices) for question in questions) != QA_CHOICES:
        raise ValueError("QA item or choice denominator changed")
    return questions


def _score_question_condition_model(
    model, questions: Sequence[ChoiceQuestion], condition: str, batch_tokens: int
):
    specifications = []
    spans = []
    for question in questions:
        if condition == "primary":
            prefix, continuations = question.prefix, question.continuations
        elif condition == "conditioned":
            prefix, continuations = question.conditioned_prefix, question.conditioned_continuations
        elif condition == "removed":
            prefix, continuations = question.removed_prefix, question.removed_continuations
        else:
            raise ValueError(f"unknown QA condition: {condition}")
        start = len(specifications)
        specifications.extend((prefix + continuation, len(prefix)) for continuation in continuations)
        spans.append((start, len(specifications)))
    flat = _score_sequences_model(model, specifications, batch_tokens)
    return [flat[start:end] for start, end in spans]


def _bounded_bootstrap(values: np.ndarray, quantiles: Sequence[float]) -> list[float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    results = np.empty(BOOTSTRAPS, dtype=np.float64)
    chunk = max(1, min(256, 2_000_000 // max(len(values), 1)))
    for start in range(0, BOOTSTRAPS, chunk):
        count = min(chunk, BOOTSTRAPS - start)
        indices = rng.integers(0, len(values), size=(count, len(values)), dtype=np.int32)
        results[start : start + count] = values[indices].mean(axis=1)
    return np.quantile(results, quantiles).tolist()


def _qa_rows(questions: Sequence[ChoiceQuestion], primary, conditioned, removed) -> list[dict]:
    rows = []
    for question, primary_ll, conditioned_ll, removed_ll in zip(questions, primary, conditioned, removed):
        lengths = np.asarray([len(choice) for choice in question.choices], dtype=np.float64)
        raw_prediction = int(np.argmax(primary_ll))
        prediction = int(np.argmax(np.asarray(primary_ll) / lengths))
        conditioned_prediction = int(np.argmax(np.asarray(conditioned_ll) / lengths))
        removed_prediction = int(np.argmax(np.asarray(removed_ll) / lengths))
        rows.append(
            {
                "task": question.task,
                "id": question.item_id,
                "gold": question.gold,
                "choices": len(question.choices),
                "answer_characters": lengths.astype(int).tolist(),
                "log_likelihood": primary_ll,
                "conditioned_log_likelihood": conditioned_ll,
                "removed_log_likelihood": removed_ll,
                "raw_prediction": raw_prediction,
                "normalized_prediction": prediction,
                "conditioned_normalized_prediction": conditioned_prediction,
                "removed_normalized_prediction": removed_prediction,
            }
        )
    return rows


def _summarize_qa(rows: Sequence[dict]) -> dict:
    tasks = {}
    for task, _, revision, expected in QA_SPECS:
        selected = [row for row in rows if row["task"] == task]
        if len(selected) != expected or len({row["id"] for row in selected}) != expected:
            raise ValueError(f"{task} result coverage changed")
        gold = np.asarray([row["gold"] for row in selected])
        raw = np.asarray([row["raw_prediction"] for row in selected])
        normalized = np.asarray([row["normalized_prediction"] for row in selected])
        removed = np.asarray([row["removed_normalized_prediction"] for row in selected])
        correct = (normalized == gold).astype(np.float64)
        conditioned = np.asarray([row["conditioned_normalized_prediction"] for row in selected])
        conditioned_correct = (conditioned == gold).astype(np.float64)
        removed_correct = (removed == gold).astype(np.float64)
        chance = np.asarray([1.0 / row["choices"] for row in selected])
        conditioned_delta = conditioned_correct - removed_correct
        conditioned_interval = _bounded_bootstrap(conditioned_delta, (0.025, 0.975))
        chance_delta = conditioned_correct - chance
        chance_interval = _bounded_bootstrap(chance_delta, (0.025, 0.975))
        tasks[task] = {
            "items": expected,
            "revision": revision,
            "raw": {"correct": int((raw == gold).sum()), "accuracy": float((raw == gold).mean())},
            "normalized": {"correct": int(correct.sum()), "accuracy": float(correct.mean())},
            "question_removed": {
                "correct": int(removed_correct.sum()),
                "accuracy": float(removed_correct.mean()),
            },
            "conditioned_minus_removed": {
                "conditioned_correct": int(conditioned_correct.sum()),
                "conditioned_accuracy": float(conditioned_correct.mean()),
                "estimate": float(conditioned_delta.mean()),
                "paired_95_interval": conditioned_interval,
                "lower_bound_above_zero": conditioned_interval[0] > 0,
            },
            "conditioned_above_item_chance": {
                "item_chance_accuracy": float(chance.mean()),
                "estimate": float(chance_delta.mean()),
                "item_bootstrap_95_interval": chance_interval,
                "lower_bound_above_zero": chance_interval[0] > 0,
            },
        }
    return tasks


def _score_qa_model(model, data_root: Path, batch_tokens: int) -> dict:
    tokenizer = load_tokenizer(data_root)
    questions = prepare_questions(data_root, tokenizer)
    primary = _score_question_condition_model(model, questions, "primary", batch_tokens)
    conditioned = _score_question_condition_model(model, questions, "conditioned", batch_tokens)
    removed = _score_question_condition_model(model, questions, "removed", batch_tokens)
    rows = _qa_rows(questions, primary, conditioned, removed)
    return {
        "status": "measured",
        "backend": "wide_model_direct_full_sequence",
        "items": len(rows),
        "choices": sum(row["choices"] for row in rows),
        "tasks": _summarize_qa(rows),
        "rows": rows,
    }


def _score_decoder_condition(decoder, questions: Sequence[ChoiceQuestion], condition: str) -> list[list[float]]:
    scores = []
    start = time.monotonic()
    for index, question in enumerate(questions):
        if condition == "primary":
            prefix, continuations = question.prefix, question.continuations
        elif condition == "conditioned":
            prefix, continuations = question.conditioned_prefix, question.conditioned_continuations
        elif condition == "removed":
            prefix, continuations = question.removed_prefix, question.removed_continuations
        else:
            raise ValueError(f"unknown QA condition: {condition}")
        scores.append(decoder.score_continuations(prefix, continuations))
        if (index + 1) % 100 == 0:
            print(
                json.dumps(
                    {
                        "phase": "qa_sparse_" + condition,
                        "items": index + 1,
                        "items_per_second": (index + 1) / max(time.monotonic() - start, 1e-9),
                    }
                ),
                flush=True,
            )
    return scores


@torch.inference_mode()
def _direct_decoder_scores(decoder, prefix: Sequence[int], continuations: Sequence[Sequence[int]]):
    results = []
    for continuation in continuations:
        sequence = tuple(prefix) + tuple(continuation)
        inputs = torch.tensor(sequence[:-1], dtype=torch.long, device=decoder.device)[None]
        logits = decoder.forward(inputs)[0, len(prefix) - 1 :]
        targets = torch.tensor(continuation, dtype=torch.long, device=decoder.device)
        ll = torch.log_softmax(logits.float(), dim=-1).gather(1, targets[:, None]).sum()
        results.append(float(ll.double().cpu()))
    return results


def _verify_cached_scores(decoder, questions, cached) -> dict:
    checked = []
    maximum = 0.0
    prediction_disagreements = 0
    for task, _, _, _ in QA_SPECS:
        index = next(i for i, question in enumerate(questions) if question.task == task)
        direct = _direct_decoder_scores(decoder, questions[index].prefix, questions[index].continuations)
        difference = max(abs(a - b) for a, b in zip(direct, cached[index]))
        maximum = max(maximum, difference)
        lengths = np.asarray([len(choice) for choice in questions[index].choices])
        if int(np.argmax(np.asarray(direct) / lengths)) != int(
            np.argmax(np.asarray(cached[index]) / lengths)
        ):
            prediction_disagreements += 1
        checked.append({"task": task, "id": questions[index].item_id, "choices": len(direct)})
    return {
        "items": checked,
        "maximum_absolute_log_likelihood_difference": maximum,
        "normalized_prediction_disagreements": prediction_disagreements,
    }


def _load_sparse_reference(path: Path, arm: str, checkpoint_path: Path, update: int) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    expected = ("complete", arm, "model", "final", str(checkpoint_path), update)
    actual = (
        value.get("status"),
        value.get("arm"),
        value.get("backend"),
        value.get("split"),
        value.get("checkpoint"),
        value.get("checkpoint_update"),
    )
    if actual != expected:
        raise ValueError(f"sparse reference does not match the final routed checkpoint: {path}")
    qa = value.get("qa")
    if qa is None or qa.get("status") != "measured" or len(qa.get("rows", ())) != QA_ITEMS:
        raise ValueError(f"sparse reference does not contain all {QA_ITEMS} QA rows: {path}")
    return qa


def _verify_reference_scores(decoder, questions, reference_rows) -> dict:
    by_key = {(row["task"], row["id"]): row for row in reference_rows}
    checked = []
    maximum = 0.0
    prediction_disagreements = 0
    conditions = (
        ("primary", "prefix", "continuations", "log_likelihood"),
        (
            "conditioned",
            "conditioned_prefix",
            "conditioned_continuations",
            "conditioned_log_likelihood",
        ),
        ("removed", "removed_prefix", "removed_continuations", "removed_log_likelihood"),
    )
    for task, _, _, _ in QA_SPECS:
        question = next(question for question in questions if question.task == task)
        reference = by_key[(task, question.item_id)]
        item_maximum = 0.0
        for condition, prefix_name, continuation_name, score_name in conditions:
            cached = decoder.score_continuations(
                getattr(question, prefix_name), getattr(question, continuation_name)
            )
            difference = max(abs(a - b) for a, b in zip(cached, reference[score_name]))
            maximum = max(maximum, difference)
            item_maximum = max(item_maximum, difference)
            lengths = np.asarray([len(choice) for choice in question.choices])
            if int(np.argmax(np.asarray(cached) / lengths)) != int(
                np.argmax(np.asarray(reference[score_name]) / lengths)
            ):
                prediction_disagreements += 1
        checked.append(
            {
                "task": task,
                "id": question.item_id,
                "conditions": [condition for condition, *_ in conditions],
                "maximum_absolute_log_likelihood_difference": item_maximum,
            }
        )
    return {
        "items": checked,
        "maximum_absolute_log_likelihood_difference": maximum,
        "normalized_prediction_disagreements": prediction_disagreements,
    }


def _score_qa_sparse(
    model,
    data_root: Path,
    reference_path: Path,
    arm: str,
    checkpoint_path: Path,
    update: int,
) -> tuple[dict, dict]:
    from nanochat.wide_decode import SparseDecoder

    tokenizer = load_tokenizer(data_root)
    questions = prepare_questions(data_root, tokenizer)
    reference_qa = _load_sparse_reference(reference_path, arm, checkpoint_path, update)
    reference_rows = reference_qa["rows"]
    dense_masked = SparseDecoder(model, sparse=False, max_seq_len=2_048)
    sparse = SparseDecoder(model, sparse=True, max_seq_len=2_048)
    reference_parity = _verify_reference_scores(dense_masked, questions, reference_rows)
    sparse_primary = _score_decoder_condition(sparse, questions, "primary")
    sparse_conditioned = _score_decoder_condition(sparse, questions, "conditioned")
    sparse_removed = _score_decoder_condition(sparse, questions, "removed")
    sparse_rows = _qa_rows(questions, sparse_primary, sparse_conditioned, sparse_removed)
    if [(row["task"], row["id"], row["gold"]) for row in reference_rows] != [
        (row["task"], row["id"], row["gold"]) for row in sparse_rows
    ]:
        raise ValueError("stored dense-masked rows do not align with sparse QA rows")
    changed = []
    maximum_score_difference = {
        "primary": 0.0,
        "conditioned": 0.0,
        "removed": 0.0,
    }
    for reference, deployed in zip(reference_rows, sparse_rows):
        for condition, key in (
            ("primary", "log_likelihood"),
            ("conditioned", "conditioned_log_likelihood"),
            ("removed", "removed_log_likelihood"),
        ):
            maximum_score_difference[condition] = max(
                maximum_score_difference[condition],
                max(abs(a - b) for a, b in zip(reference[key], deployed[key])),
            )
        if (
            reference["raw_prediction"] != deployed["raw_prediction"]
            or reference["normalized_prediction"] != deployed["normalized_prediction"]
        ):
            changed.append(
                {
                    "task": reference["task"],
                    "id": reference["id"],
                    "gold": reference["gold"],
                    "dense_masked_raw": reference["raw_prediction"],
                    "sparse_raw": deployed["raw_prediction"],
                    "dense_masked_normalized": reference["normalized_prediction"],
                    "sparse_normalized": deployed["normalized_prediction"],
                    "dense_masked_log_likelihood": reference["log_likelihood"],
                    "sparse_log_likelihood": deployed["log_likelihood"],
                }
            )
    qa = {
        "status": "measured",
        "backend": "sparse_decoder_cached_prefill_and_continuations",
        "precision": "BF16 backbone with FP32 router and mask scores",
        "router_backend": (
            "offline_compiled_fused_fp32" if sparse.device.type == "cuda" else "torch_fp32"
        ),
        "items": len(sparse_rows),
        "choices": sum(row["choices"] for row in sparse_rows),
        "tasks": _summarize_qa(sparse_rows),
        "rows": sparse_rows,
        "cache_vs_direct": _verify_cached_scores(sparse, questions, sparse_primary),
    }
    reference = {
        "backend": "stored_wide_model_direct_full_sequence_with_cached_parity",
        "precision": "BF16 backbone with FP32 router and mask scores",
        "cached_parity_router_backend": (
            "offline_compiled_fused_fp32"
            if dense_masked.device.type == "cuda"
            else "torch_fp32"
        ),
        "source": str(reference_path),
        "tasks": _summarize_qa(reference_rows),
        "cache_vs_stored_direct": reference_parity,
        "maximum_absolute_choice_log_likelihood_difference": maximum_score_difference,
        "changed_choices": changed,
        "changed_choice_count": len(changed),
    }
    return qa, reference


def _atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists():
        temporary.unlink()
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _source_paths(data_root: Path) -> dict:
    return {
        "text_shard": str(
            (data_root / "fineweb-followup/base/base_data/shard_00239.parquet").resolve()
        ),
        "tokenizer": str(data_root / "fineweb-followup/base/tokenizer/tokenizer.pkl"),
        "qa": {
            task: str((data_root / "k2-horizon/data" / f"{task}-test.parquet").resolve())
            for task, _, _, _ in QA_SPECS
        },
    }


def _validate_existing_output(
    path: Path,
    root: Path,
    data_root: Path,
    arm: str,
    split: str,
    update: int,
    backend: str,
    reference: Path | None,
) -> bool:
    if not path.exists():
        return False
    value = json.loads(path.read_text(encoding="utf-8"))
    expected = (
        "complete",
        str(root.resolve()),
        str(data_root.resolve()),
        arm,
        split,
        update,
        backend,
        str(reference.resolve()) if reference is not None else None,
    )
    actual = (
        value.get("status"),
        value.get("root"),
        value.get("data_root", str(root.parent.resolve())),
        value.get("arm"),
        value.get("split"),
        value.get("checkpoint_update"),
        value.get("backend"),
        value.get("reference"),
    )
    if actual != expected:
        raise ValueError(f"existing output does not match requested evaluation: {path}")
    print(json.dumps({"status": "skipped_complete", "output": str(path.resolve()), "update": update}))
    return True


def evaluate(args) -> None:
    root = args.root.resolve()
    data_root = (args.data_root or root.parent).resolve()
    output = args.output.resolve()
    if args.backend == "sparse" and (not ARM_CONFIGS[args.arm].expert or args.split != "final"):
        raise ValueError("the sparse backend is available only for routed arms on the final split")
    checkpoint_path = (root / f"{args.arm}.pt").resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    update = _read_checkpoint_update(checkpoint_path)
    expected_update = _expected_update(args.split, output)
    if expected_update is not None and update != expected_update:
        raise ValueError(f"checkpoint is at update {update}, expected {expected_update}")
    if args.split == "dev" and expected_update is None and update not in (2_064, 8_256):
        raise ValueError(f"development scoring requires update 2064 or 8256, got {update}")
    if _validate_existing_output(
        output, root, data_root, args.arm, args.split, update, args.backend, args.reference
    ):
        return
    if output.exists():
        raise FileExistsError(output)
    model, loaded_update, loaded_path = _load_checkpoint(root, args.arm, args.device)
    if loaded_update != update or loaded_path != checkpoint_path:
        raise ValueError("checkpoint changed while the evaluation was starting")
    _validate_inference_layout(model, args.device)
    started = time.time()
    if args.backend == "sparse":
        text = {
            "status": "unmeasured",
            "reason": "batch_one_full_final_nll_impractical; sparse deployment QA is measured separately",
            "documents": TEXT_EXPECTED["final"]["documents"],
            "distinct_document_groups": TEXT_EXPECTED["final"]["distinct_documents"],
            "expected_targets": TEXT_EXPECTED["final"]["targets"],
            "scored_targets": 0,
            "estimated_gpu_hours_per_measured_ms_per_token": 13.7,
        }
        qa, deployment_reference = _score_qa_sparse(
            model, data_root, args.reference.resolve(), args.arm, checkpoint_path, update
        )
    else:
        text = _score_text(
            model,
            data_root,
            args.split,
            checkpoint_path,
            update,
            output,
            args.batch_tokens,
        )
        qa = _score_qa_model(model, data_root, args.batch_tokens) if args.split == "final" else None
        deployment_reference = None
    result = {
        "status": "complete",
        "schema_version": SCHEMA_VERSION,
        "root": str(root),
        "data_root": str(data_root),
        "arm": args.arm,
        "variant": model.variant,
        "expert_width": model.expert_width,
        "density": model.density,
        "static_masks": model.static_masks,
        "backend": args.backend,
        "split": args.split,
        "checkpoint": str(checkpoint_path),
        "checkpoint_update": update,
        "reference": str(args.reference.resolve()) if args.reference is not None else None,
        "device": str(model.emb.weight.device),
        "sources": _source_paths(data_root),
        "text": text,
        "qa": qa,
        "deployment_reference": deployment_reference,
        "started_unix": started,
        "finished_unix": time.time(),
    }
    _atomic_write_json(output, result)
    partial = _partial_path(output)
    if partial.exists():
        partial.unlink()
    print(json.dumps({"status": "complete", "output": str(output), "update": update}), flush=True)


def _bootstrap_nll_ratio(left_rows: Sequence[dict], right_rows: Sequence[dict]) -> dict:
    if len(left_rows) != len(right_rows):
        raise ValueError("NLL group counts differ")
    for left, right in zip(left_rows, right_rows):
        if (left["sha256"], left["targets"], left["multiplicity"]) != (
            right["sha256"], right["targets"], right["multiplicity"]
        ):
            raise ValueError("NLL exact-text groups or denominators differ")
    left_nll = np.asarray([row["nll_sum"] for row in left_rows], dtype=np.float64)
    right_nll = np.asarray([row["nll_sum"] for row in right_rows], dtype=np.float64)
    targets = np.asarray([row["targets"] for row in left_rows], dtype=np.float64)
    ratios = np.empty(BOOTSTRAPS, dtype=np.float64)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    chunk = max(1, min(32, 2_000_000 // max(len(left_rows), 1)))
    for start in range(0, BOOTSTRAPS, chunk):
        count = min(chunk, BOOTSTRAPS - start)
        indices = rng.integers(0, len(left_rows), size=(count, len(left_rows)), dtype=np.int32)
        token_sum = targets[indices].sum(axis=1)
        left_mean = left_nll[indices].sum(axis=1) / token_sum
        right_mean = right_nll[indices].sum(axis=1) / token_sum
        ratios[start : start + count] = right_mean / left_mean
    point = right_nll.sum() / targets.sum() / (left_nll.sum() / targets.sum())
    upper = float(np.quantile(ratios, 0.95))
    return {
        "status": "measured",
        "ratio": float(point),
        "upper_one_sided_95": upper,
        "margin": 1.05,
        "passes": upper < 1.05,
        "resamples": BOOTSTRAPS,
        "seed": BOOTSTRAP_SEED,
        "resampling_unit": "exact_text_group_with_token_weighting",
    }


def _compare_qa(left: dict, right: dict) -> dict:
    left_rows = left["rows"]
    right_rows = right["rows"]
    if len(left_rows) != QA_ITEMS or len(right_rows) != QA_ITEMS:
        raise ValueError("QA comparison requires all 4,048 items")
    tasks = {}
    for task, _, _, expected in QA_SPECS:
        a = [row for row in left_rows if row["task"] == task]
        b = [row for row in right_rows if row["task"] == task]
        if len(a) != expected or len(b) != expected:
            raise ValueError(f"{task} comparison is incomplete")
        if [(row["id"], row["gold"]) for row in a] != [(row["id"], row["gold"]) for row in b]:
            raise ValueError(f"{task} item order differs")
        left_correct = np.asarray([row["normalized_prediction"] == row["gold"] for row in a], dtype=np.int8)
        right_correct = np.asarray([row["normalized_prediction"] == row["gold"] for row in b], dtype=np.int8)
        left_raw = np.asarray([row["raw_prediction"] == row["gold"] for row in a], dtype=np.int8)
        right_raw = np.asarray([row["raw_prediction"] == row["gold"] for row in b], dtype=np.int8)
        delta = right_correct - left_correct
        raw_delta = right_raw - left_raw
        lower = _bounded_bootstrap(delta.astype(np.float64), (0.05,))[0]
        changed = []
        for left_row, right_row in zip(a, b):
            if (
                left_row["normalized_prediction"] != right_row["normalized_prediction"]
                or left_row["raw_prediction"] != right_row["raw_prediction"]
            ):
                changed.append(
                    {
                        "id": left_row["id"],
                        "gold": left_row["gold"],
                        "left_prediction": left_row["normalized_prediction"],
                        "right_prediction": right_row["normalized_prediction"],
                        "left_raw_prediction": left_row["raw_prediction"],
                        "right_raw_prediction": right_row["raw_prediction"],
                    }
                )
        tasks[task] = {
            "items": expected,
            "left_correct": int(left_correct.sum()),
            "right_correct": int(right_correct.sum()),
            "delta": float(delta.mean()),
            "lower_one_sided_95": lower,
            "margin": -0.05,
            "passes": lower > -0.05,
            "gained": int((delta == 1).sum()),
            "lost": int((delta == -1).sum()),
            "raw": {
                "left_correct": int(left_raw.sum()),
                "right_correct": int(right_raw.sum()),
                "delta": float(raw_delta.mean()),
                "gained": int((raw_delta == 1).sum()),
                "lost": int((raw_delta == -1).sum()),
            },
            "changed_choice_count": len(changed),
            "changed_choices": changed,
            "resamples": BOOTSTRAPS,
            "seed": BOOTSTRAP_SEED,
        }
    return tasks


def compare(args) -> None:
    output = args.output.resolve()
    if output.exists():
        value = json.loads(output.read_text(encoding="utf-8"))
        if value.get("status") == "complete" and value.get("left") == str(args.compare[0].resolve()) and value.get("right") == str(args.compare[1].resolve()):
            print(json.dumps({"status": "skipped_complete", "output": str(output)}))
            return
        raise FileExistsError(output)
    left = json.loads(args.compare[0].read_text(encoding="utf-8"))
    right = json.loads(args.compare[1].read_text(encoding="utf-8"))
    if left.get("status") != "complete" or right.get("status") != "complete":
        raise ValueError("comparison inputs must be complete")
    if left["split"] != right["split"]:
        raise ValueError("comparison splits differ")
    if left.get("qa") is not None and right.get("qa") is not None:
        qa = _compare_qa(left["qa"], right["qa"])
    else:
        qa = None
    if left["text"]["status"] == "measured" and right["text"]["status"] == "measured":
        nll = _bootstrap_nll_ratio(left["text"]["groups"], right["text"]["groups"])
    else:
        nll = {
            "status": "unmeasured",
            "left_status": left["text"]["status"],
            "right_status": right["text"]["status"],
            "reason": right["text"].get("reason") or left["text"].get("reason"),
            "passes": None,
        }
    qa_passes = None if qa is None else all(task["passes"] for task in qa.values())
    quality_passes = (
        None
        if qa_passes is None
        else nll["status"] == "measured" and nll["passes"] and qa_passes
    )
    result = {
        "status": "complete",
        "schema_version": SCHEMA_VERSION,
        "root": str(args.root.resolve()),
        "left": str(args.compare[0].resolve()),
        "right": str(args.compare[1].resolve()),
        "split": left["split"],
        "left_arm": left["arm"],
        "right_arm": right["arm"],
        "left_backend": left["backend"],
        "right_backend": right["backend"],
        "nll": nll,
        "qa": qa,
        "quality_retention_passes": quality_passes,
        "combined_quality_and_speed_claim": "not_evaluated_here",
    }
    _atomic_write_json(output, result)
    print(json.dumps({"status": "complete", "output": str(output)}), flush=True)


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="output directory containing the selected arm checkpoint")
    parser.add_argument("--data-root", type=Path, help="directory containing fineweb-followup and k2-horizon evaluation data")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--split", choices=("dev", "final"))
    parser.add_argument("--backend", choices=("model", "sparse"), default="model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-tokens", type=int, default=8_192)
    parser.add_argument("--compare", nargs=2, type=Path, metavar=("LEFT_JSON", "RIGHT_JSON"))
    parser.add_argument("--reference", type=Path, help="completed final model-quality JSON for sparse QA")
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    if args.compare is None and (args.arm is None or args.split is None):
        parser.error("evaluation requires --arm and --split")
    if args.backend == "sparse" and args.reference is None:
        parser.error("--backend sparse requires --reference")
    if args.backend != "sparse" and args.reference is not None:
        parser.error("--reference is only valid with --backend sparse")
    if args.compare is not None and (
        args.arm is not None
        or args.split is not None
        or args.backend != "model"
        or args.reference is not None
        or args.data_root is not None
    ):
        parser.error("--compare cannot be combined with evaluation-only options")
    if args.batch_tokens < 2_048:
        parser.error("--batch-tokens must be at least 2048")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.compare is not None:
        compare(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
