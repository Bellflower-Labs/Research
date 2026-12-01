"""Evaluate mirrored wide checkpoints and resume unfinished arms on the laptop."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from typing import Any, Sequence


REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path("/mnt/d/nanochat-experts")
DEFAULT_ROOT = DATA_ROOT / "wide-cloud-results"
DEFAULT_BASELINE = DATA_ROOT / "wide-results"
ALL_ARMS = ("dense", "soe", "soe15", "soe35", "static25")
CONTROLS = ("dense", "soe")
VARIANTS = ("soe15", "soe35", "static25")
ROUTED = ("soe", "soe15", "soe35", "static25")
DEV_UPDATES = (2_064, 8_256)
FINAL_UPDATE = 16_512
QA_TASKS = ("ARC-Challenge", "ARC-Easy", "OpenBookQA")
LOCAL_MICROBATCH = 4
TARGETS_PER_UPDATE = 65_536


@dataclass(frozen=True)
class Settings:
    root: Path
    baseline_root: Path
    data_root: Path
    dense_root: Path
    python: Path
    dense_root_explicit: bool = False


@dataclass(frozen=True)
class CheckpointChoice:
    arm: str
    origin: str
    root: Path
    path: Path
    info: dict[str, Any]


_SCHEMAS: dict[bool, dict[str, tuple[tuple[int, ...], str]]] = {}


def settings_from(args: argparse.Namespace) -> Settings:
    baseline = args.baseline_root.resolve()
    return Settings(
        root=args.root.resolve(),
        baseline_root=baseline,
        data_root=args.data_root.resolve(),
        dense_root=(args.dense_root or baseline).resolve(),
        # Keep the virtual-environment entry point itself. Resolving its symlink
        # selects the base uv interpreter and drops the venv site-packages.
        python=Path(os.path.abspath(args.python.expanduser())),
        dense_root_explicit=args.dense_root is not None,
    )


def arm_root(settings: Settings, arm: str) -> Path:
    return settings.root / arm


def cloud_checkpoint(settings: Settings, arm: str) -> Path:
    return arm_root(settings, arm) / f"{arm}.pt"


def baseline_checkpoint(settings: Settings, arm: str) -> Path:
    return settings.baseline_root / f"{arm}.pt"


def milestone_root(settings: Settings, arm: str, update: int) -> Path:
    return arm_root(settings, arm) / f"u{update:06d}"


def milestone_checkpoint(settings: Settings, arm: str, update: int) -> Path:
    return milestone_root(settings, arm, update) / f"{arm}.pt"


def quality_name(arm: str, update: int, split: str, sparse: bool = False) -> str:
    suffix = "-sparse" if sparse else ""
    return f"quality-{arm}-u{update:06d}-{split}{suffix}.json"


def baseline_quality(
    settings: Settings, arm: str, update: int, split: str, sparse: bool = False
) -> Path:
    return settings.baseline_root / quality_name(arm, update, split, sparse)


def arm_quality(
    settings: Settings, arm: str, update: int, split: str, sparse: bool = False
) -> Path:
    root = milestone_root(settings, arm, update) if split == "dev" else arm_root(settings, arm)
    return root / quality_name(arm, update, split, sparse)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def model_schema(arm: str, torch: Any) -> dict[str, tuple[tuple[int, ...], str]]:
    expert = arm != "dense"
    if expert not in _SCHEMAS:
        if expert:
            from nanochat.wide_model import EXPERTS, HIDDEN, LAYERS, WIDTH

            schema = model_schema("dense", torch).copy()
            for layer in range(LAYERS):
                schema[f"blocks.{layer}.scores"] = ((EXPERTS, HIDDEN), "torch.float32")
                schema[f"blocks.{layer}.router.weight"] = (
                    (EXPERTS, WIDTH),
                    "torch.float32",
                )
            _SCHEMAS[expert] = schema
        else:
            from nanochat.wide_model import make_wide_model

            with torch.device("meta"):
                model = make_wide_model("dense")
            _SCHEMAS[expert] = {
                name: (tuple(tensor.shape), str(tensor.dtype))
                for name, tensor in model.state_dict().items()
            }
    return _SCHEMAS[expert]


def count_cpu_tensors(value: Any, torch: Any) -> int:
    if isinstance(value, torch.Tensor):
        if value.device.type != "cpu":
            raise ValueError(f"checkpoint tensor is on {value.device}, expected CPU mmap")
        return 1
    if isinstance(value, dict):
        return sum(count_cpu_tensors(child, torch) for child in value.values())
    if isinstance(value, (list, tuple)):
        return sum(count_cpu_tensors(child, torch) for child in value)
    return 0


def validate_checkpoint(
    path: Path,
    arm: str,
    *,
    resumable: bool,
    expected_update: int | None = None,
) -> dict[str, Any]:
    import torch
    from nanochat.wide_model import wide_model_config

    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError(f"checkpoint is not a mapping: {path}")
    update = payload.get("update")
    if not isinstance(update, int) or not 0 <= update <= FINAL_UPDATE:
        raise ValueError(f"invalid completed update in {path}: {update!r}")
    if expected_update is not None and update != expected_update:
        raise ValueError(f"{path} is at update {update}, expected {expected_update}")
    if payload.get("arm") != arm:
        raise ValueError(f"{path} records arm {payload.get('arm')!r}, expected {arm!r}")
    config = payload.get("config")
    expected_config = asdict(wide_model_config(arm))
    if config is None and arm not in CONTROLS:
        raise ValueError(f"{path} lacks model configuration for {arm}")
    if config is not None and config != expected_config:
        raise ValueError(f"{path} model configuration does not match {arm}")
    state = payload.get("model")
    if not isinstance(state, dict):
        raise ValueError(f"{path} lacks a model state dictionary")
    normalized = {name.removeprefix("_orig_mod."): tensor for name, tensor in state.items()}
    schema = model_schema(arm, torch)
    if normalized.keys() != schema.keys():
        missing = sorted(schema.keys() - normalized.keys())
        extra = sorted(normalized.keys() - schema.keys())
        raise ValueError(f"{path} model keys differ, missing={missing[:3]}, extra={extra[:3]}")
    for name, tensor in normalized.items():
        shape, dtype = schema[name]
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{path} model value {name} is not a tensor")
        actual = tensor.device.type, tuple(tensor.shape), str(tensor.dtype)
        if actual != ("cpu", shape, dtype):
            raise ValueError(f"{path} model value {name} is {actual}, expected CPU {shape} {dtype}")
    model_tensors = count_cpu_tensors(state, torch)
    if resumable:
        optimizer = payload.get("optimizer")
        if not isinstance(optimizer, dict) or not optimizer.get("param_groups"):
            raise ValueError(f"{path} lacks optimizer parameter groups")
        if update and not optimizer.get("state"):
            raise ValueError(f"{path} lacks optimizer state at update {update}")
        rng = payload.get("rng")
        if not isinstance(rng, dict) or not isinstance(rng.get("cpu"), torch.Tensor):
            raise ValueError(f"{path} lacks CPU RNG state")
        expected_cursor = {"historical_step": update // 8, "lane": update % 8}
        if payload.get("replay_cursor") != expected_cursor:
            raise ValueError(f"{path} replay cursor does not match update {update}")
        optimizer_tensors = count_cpu_tensors(optimizer, torch)
        rng_tensors = count_cpu_tensors(rng, torch)
    else:
        forbidden = sorted({"optimizer", "rng", "replay_cursor"} & payload.keys())
        if forbidden:
            raise ValueError(f"weights-only snapshot {path} contains {forbidden}")
        optimizer_tensors = 0
        rng_tensors = 0
    return {
        "path": str(path.resolve()),
        "arm": arm,
        "update": update,
        "resumable": resumable,
        "bytes": path.stat().st_size,
        "model_tensors": model_tensors,
        "optimizer_tensors": optimizer_tensors,
        "rng_tensors": rng_tensors,
        "replay_cursor": payload.get("replay_cursor"),
        "load": "torch.load(map_location='cpu', mmap=True, weights_only=False)",
    }


def select_control_checkpoint(
    settings: Settings, arm: str
) -> tuple[CheckpointChoice, dict[str, str]]:
    candidates = [
        ("baseline", settings.baseline_root, baseline_checkpoint(settings, arm)),
        ("cloud", arm_root(settings, arm), cloud_checkpoint(settings, arm)),
    ]
    if arm == "dense" and settings.dense_root_explicit:
        explicit = settings.dense_root / "dense.pt"
        if explicit not in {path for _, _, path in candidates}:
            candidates.append(("dense-root", settings.dense_root, explicit))
    valid = []
    rejected = {}
    for origin, root, path in candidates:
        if not path.exists():
            rejected[origin] = "missing"
            continue
        try:
            info = validate_checkpoint(path, arm, resumable=True)
        except Exception as error:
            rejected[origin] = str(error)
            continue
        valid.append(CheckpointChoice(arm, origin, root, path, info))
    if not valid:
        raise FileNotFoundError(f"no valid resumable {arm} checkpoint: {rejected}")

    def rank(choice: CheckpointChoice) -> tuple[int, int]:
        update = choice.info["update"]
        if update == FINAL_UPDATE and arm == "dense" and choice.origin == "baseline":
            preference = 2
        elif choice.origin == "cloud":
            preference = 1
        else:
            preference = 0
        return update, preference

    return max(valid, key=rank), rejected


def stage_control_for_resume(settings: Settings, choice: CheckpointChoice) -> CheckpointChoice:
    target = cloud_checkpoint(settings, choice.arm)
    if choice.path == target:
        return choice
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    shutil.copyfile(choice.path, temporary)
    os.replace(temporary, target)
    info = validate_checkpoint(
        target,
        choice.arm,
        resumable=True,
        expected_update=choice.info["update"],
    )
    return CheckpointChoice(choice.arm, "cloud", target.parent, target, info)


def stage_milestone(settings: Settings, arm: str, update: int) -> Path:
    import torch

    source = cloud_checkpoint(settings, arm)
    validate_checkpoint(source, arm, resumable=True, expected_update=update)
    target = milestone_checkpoint(settings, arm, update)
    if target.exists():
        validate_checkpoint(target, arm, resumable=False, expected_update=update)
        return target
    payload = torch.load(source, map_location="cpu", mmap=True, weights_only=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    torch.save(
        {
            "model": payload["model"],
            "update": payload["update"],
            "arm": payload["arm"],
            "config": payload.get("config"),
        },
        temporary,
    )
    os.replace(temporary, target)
    validate_checkpoint(target, arm, resumable=False, expected_update=update)
    return target


def validate_quality(
    path: Path,
    *,
    root: Path,
    data_root: Path,
    arm: str,
    split: str,
    update: int,
    backend: str = "model",
    reference: Path | None = None,
) -> dict[str, Any]:
    value = read_json(path)
    expected = (
        "complete",
        str(root.resolve()),
        str(data_root.resolve()),
        arm,
        split,
        update,
        backend,
        str(reference.resolve()) if reference else None,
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
        raise ValueError(f"quality output does not match its requested evaluation: {path}")
    return value


def validate_comparison(path: Path, left: Path, right: Path) -> dict[str, Any]:
    value = read_json(path)
    actual = value.get("status"), value.get("left"), value.get("right")
    expected = "complete", str(left.resolve()), str(right.resolve())
    if actual != expected:
        raise ValueError(f"comparison output does not match its inputs: {path}")
    return value


def run_module(settings: Settings, module: str, arguments: Sequence[str | Path]) -> None:
    if module in {"wide_train", "wide_quality", "wide_routes", "wide_speed"}:
        require_gpu_idle()
    command = [str(settings.python), "-u", "-m", f"scripts.{module}"]
    command.extend(str(argument) for argument in arguments)
    print(shlex.join(command), flush=True)
    subprocess.run(command, cwd=REPO, check=True)


def ensure_training(settings: Settings, arm: str, until: int) -> dict[str, Any]:
    path = cloud_checkpoint(settings, arm)
    if path.exists():
        info = validate_checkpoint(path, arm, resumable=True)
        if info["update"] > until:
            milestone = milestone_checkpoint(settings, arm, until)
            if until in DEV_UPDATES and milestone.exists():
                return info
            raise RuntimeError(f"{path} passed update {until} without {milestone}")
        if info["update"] == until:
            return info
    run_module(
        settings,
        "wide_train",
        [
            "--root",
            arm_root(settings, arm),
            "--replay",
            settings.data_root / "fineweb-followup/base/jan7_d12_replay.npy",
            "--microbatch",
            str(LOCAL_MICROBATCH),
            "--arm",
            arm,
            "--until",
            str(until),
        ],
    )
    return validate_checkpoint(path, arm, resumable=True, expected_update=until)


def ensure_control_training(settings: Settings, arm: str) -> CheckpointChoice:
    choice, _ = select_control_checkpoint(settings, arm)
    update = choice.info["update"]
    if update == FINAL_UPDATE:
        return choice
    if update > FINAL_UPDATE:
        raise ValueError(f"{choice.path} is beyond final update {FINAL_UPDATE}")
    choice = stage_control_for_resume(settings, choice)
    run_module(
        settings,
        "wide_train",
        [
            "--root",
            choice.root,
            "--replay",
            settings.data_root / "fineweb-followup/base/jan7_d12_replay.npy",
            "--microbatch",
            str(LOCAL_MICROBATCH),
            "--arm",
            arm,
            "--until",
            str(FINAL_UPDATE),
        ],
    )
    info = validate_checkpoint(
        choice.path,
        arm,
        resumable=True,
        expected_update=FINAL_UPDATE,
    )
    return CheckpointChoice(arm, "cloud", choice.root, choice.path, info)


def ensure_quality(
    settings: Settings,
    *,
    input_root: Path,
    output: Path,
    arm: str,
    split: str,
    update: int,
    backend: str = "model",
    reference: Path | None = None,
) -> Path:
    if output.exists():
        validate_quality(
            output,
            root=input_root,
            data_root=settings.data_root,
            arm=arm,
            split=split,
            update=update,
            backend=backend,
            reference=reference,
        )
        return output
    arguments: list[str | Path] = [
        "--root",
        input_root,
        "--data-root",
        settings.data_root,
        "--arm",
        arm,
        "--split",
        split,
    ]
    if backend == "sparse":
        if reference is None:
            raise ValueError("sparse quality requires a model-quality reference")
        arguments.extend(("--backend", "sparse", "--reference", reference))
    arguments.append(output)
    run_module(settings, "wide_quality", arguments)
    validate_quality(
        output,
        root=input_root,
        data_root=settings.data_root,
        arm=arm,
        split=split,
        update=update,
        backend=backend,
        reference=reference,
    )
    return output


def ensure_comparison(settings: Settings, left: Path, right: Path, output: Path) -> Path:
    if output.exists():
        validate_comparison(output, left, right)
        return output
    run_module(
        settings,
        "wide_quality",
        ["--root", settings.root, "--compare", left, right, output],
    )
    validate_comparison(output, left, right)
    return output


def select_control_quality(settings: Settings, arm: str, update: int, split: str) -> Path:
    canonical = baseline_quality(settings, arm, update, split)
    if canonical.exists():
        validate_quality(
            canonical,
            root=settings.baseline_root,
            data_root=settings.data_root,
            arm=arm,
            split=split,
            update=update,
        )
        return canonical
    raise FileNotFoundError(f"missing canonical control result: {canonical}")


def ensure_control_final_quality(
    settings: Settings, choice: CheckpointChoice
) -> Path:
    canonical = baseline_quality(settings, choice.arm, FINAL_UPDATE, "final")
    if choice.root == settings.baseline_root and canonical.exists():
        validate_quality(
            canonical,
            root=choice.root,
            data_root=settings.data_root,
            arm=choice.arm,
            split="final",
            update=FINAL_UPDATE,
        )
        return canonical
    output = arm_root(settings, choice.arm) / quality_name(
        choice.arm, FINAL_UPDATE, "final"
    )
    return ensure_quality(
        settings,
        input_root=choice.root,
        output=output,
        arm=choice.arm,
        split="final",
        update=FINAL_UPDATE,
    )


def routes_path(settings: Settings, arm: str) -> Path:
    name = "routes-u016512.json" if arm == "soe" else f"routes-{arm}-u016512.json"
    return arm_root(settings, arm) / name


def ensure_routes(settings: Settings, arm: str, root: Path | None = None) -> Path:
    root = root or arm_root(settings, arm)
    checkpoint = root / f"{arm}.pt"
    validate_checkpoint(checkpoint, arm, resumable=True, expected_update=FINAL_UPDATE)
    name = "routes-u016512.json" if arm == "soe" else f"routes-{arm}-u016512.json"
    output = root / name
    if output.exists():
        value = read_json(output)
        actual = (
            value.get("arm", "soe" if arm == "soe" else None),
            value.get("update"),
            value.get("checkpoint"),
            value.get("data_root"),
            "cross_document_reassignment" in value,
        )
        expected = (
            arm,
            FINAL_UPDATE,
            str(checkpoint.resolve()),
            str(settings.data_root.resolve()),
            True,
        )
        if actual != expected:
            raise ValueError(f"route output does not match the final arm evaluation: {output}")
        return output
    run_module(
        settings,
        "wide_routes",
        ["--root", root, "--data-root", settings.data_root, "--arm", arm, "--final"],
    )
    return ensure_routes(settings, arm, root)


def speed_path(settings: Settings, arm: str) -> Path:
    return arm_root(settings, arm) / "speed-final.json"


def ensure_speed(
    settings: Settings,
    arm: str,
    *,
    routed_root: Path | None = None,
    dense_root: Path | None = None,
) -> Path:
    root = routed_root or arm_root(settings, arm)
    dense_root = dense_root or settings.dense_root
    routed = root / f"{arm}.pt"
    dense = dense_root / "dense.pt"
    validate_checkpoint(routed, arm, resumable=True, expected_update=FINAL_UPDATE)
    validate_checkpoint(dense, "dense", resumable=True, expected_update=FINAL_UPDATE)
    output = speed_path(settings, arm)
    if output.exists():
        value = read_json(output)
        checkpoints = value.get("checkpoints", {})
        actual = (
            value.get("status"),
            value.get("mode"),
            value.get("arm"),
            checkpoints.get("dense_checkpoint"),
            checkpoints.get("routed_checkpoint"),
            checkpoints.get("dense_update"),
            checkpoints.get("routed_update"),
        )
        expected = (
            "complete",
            "final",
            arm,
            str(dense),
            str(routed),
            FINAL_UPDATE,
            FINAL_UPDATE,
        )
        if actual != expected:
            raise ValueError(f"speed output does not match the paired checkpoints: {output}")
        return output
    run_module(
        settings,
        "wide_speed",
        [
            "--root",
            root,
            "--arm",
            arm,
            "--dense-root",
            dense_root,
            "--data-root",
            settings.data_root,
        ],
    )
    return ensure_speed(
        settings,
        arm,
        routed_root=root,
        dense_root=dense_root,
    )


def select_sparse_quality(settings: Settings, arm: str, reference: Path) -> Path:
    reference_value = read_json(reference)
    input_root = Path(reference_value["root"]).resolve()
    canonical = baseline_quality(settings, arm, FINAL_UPDATE, "final", sparse=True)
    if arm == "soe" and input_root == settings.baseline_root and canonical.exists():
        validate_quality(
            canonical,
            root=settings.baseline_root,
            data_root=settings.data_root,
            arm=arm,
            split="final",
            update=FINAL_UPDATE,
            backend="sparse",
            reference=reference,
        )
        return canonical
    return ensure_quality(
        settings,
        input_root=input_root,
        output=arm_quality(settings, arm, FINAL_UPDATE, "final", sparse=True),
        arm=arm,
        split="final",
        update=FINAL_UPDATE,
        backend="sparse",
        reference=reference,
    )


def select_routes(settings: Settings, arm: str, routed_root: Path) -> Path:
    canonical = settings.baseline_root / "routes-u016512.json"
    if arm == "soe" and routed_root == settings.baseline_root and canonical.exists():
        value = read_json(canonical)
        expected = (
            "soe",
            FINAL_UPDATE,
            str(baseline_checkpoint(settings, "soe").resolve()),
            str(settings.data_root),
            True,
        )
        actual = (
            value.get("arm", "soe"),
            value.get("update"),
            value.get("checkpoint"),
            value.get("data_root"),
            "cross_document_reassignment" in value,
        )
        if actual != expected:
            raise ValueError(f"canonical route result does not match final SoE: {canonical}")
        return canonical
    if routed_root == settings.baseline_root:
        raise RuntimeError("route evaluation would mutate the legacy baseline root")
    return ensure_routes(settings, arm, routed_root)


def select_speed(
    settings: Settings, arm: str, *, routed_root: Path, dense_root: Path
) -> Path:
    canonical = settings.baseline_root / "speed-final.json"
    if (
        arm == "soe"
        and routed_root == settings.baseline_root
        and dense_root == settings.baseline_root
        and canonical.exists()
    ):
        value = read_json(canonical)
        checkpoints = value.get("checkpoints", {})
        expected = (
            "complete",
            "final",
            "soe",
            str(baseline_checkpoint(settings, "dense")),
            str(baseline_checkpoint(settings, "soe")),
            FINAL_UPDATE,
            FINAL_UPDATE,
        )
        actual = (
            value.get("status"),
            value.get("mode"),
            value.get("arm", "soe"),
            checkpoints.get("dense_checkpoint"),
            checkpoints.get("routed_checkpoint", checkpoints.get("soe_checkpoint")),
            checkpoints.get("dense_update"),
            checkpoints.get("routed_update", checkpoints.get("soe_update")),
        )
        if actual != expected:
            raise ValueError(f"canonical speed result does not match final SoE: {canonical}")
        return canonical
    if routed_root == settings.baseline_root:
        raise RuntimeError("speed evaluation would mutate the legacy baseline root")
    return ensure_speed(
        settings,
        arm,
        routed_root=routed_root,
        dense_root=dense_root,
    )


def validate_inputs(settings: Settings) -> None:
    inputs = (
        settings.data_root / "fineweb-followup/base/jan7_d12_replay.npy",
        settings.data_root / "fineweb-followup/base/base_data/shard_00239.parquet",
        settings.data_root / "fineweb-followup/base/tokenizer/tokenizer.pkl",
        *(settings.data_root / "k2-horizon/data" / f"{task}-test.parquet" for task in QA_TASKS),
    )
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing sweep inputs: {missing}")
    if not settings.python.is_file():
        raise FileNotFoundError(settings.python)


def require_baseline_idle(settings: Settings) -> None:
    lock_path = settings.baseline_root / "campaign.lock"
    if not lock_path.exists():
        return
    with lock_path.open("r") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"baseline campaign still holds {lock_path}") from error
        fcntl.flock(handle, fcntl.LOCK_UN)


def require_gpu_idle() -> None:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        capture_output=True,
    )
    if result.returncode:
        raise RuntimeError(f"nvidia-smi compute-process query failed: {result.stderr.strip()}")
    active = [
        line.strip()
        for line in result.stdout.splitlines()
        if line.strip() and not line.lstrip().startswith("No running processes")
    ]
    if active:
        raise RuntimeError(f"local GPU compute jobs are active: {active}")


def checkpoint_readiness(path: Path, arm: str, update: int) -> tuple[bool, str | None]:
    if not path.exists():
        return False, "missing"
    try:
        validate_checkpoint(path, arm, resumable=True, expected_update=update)
    except Exception as error:
        return False, str(error)
    return True, None


def compare_available_final(settings: Settings, qualities: dict[str, Path]) -> list[Path]:
    outputs = []
    root = settings.root / "comparisons/final"
    if "dense" in qualities:
        for arm in ROUTED:
            if arm in qualities:
                outputs.append(
                    ensure_comparison(
                        settings,
                        qualities["dense"],
                        qualities[arm],
                        root / f"dense-vs-{arm}.json",
                    )
                )
    if "soe" in qualities:
        for arm in VARIANTS:
            if arm in qualities:
                outputs.append(
                    ensure_comparison(
                        settings,
                        qualities["soe"],
                        qualities[arm],
                        root / f"soe-vs-{arm}.json",
                    )
                )
    return outputs


def evaluate_ready(settings: Settings) -> dict[str, Any]:
    require_baseline_idle(settings)
    require_gpu_idle()
    validate_inputs(settings)
    settings.root.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "status": "complete",
        "mode": "evaluate-ready",
        "trained": False,
        "development": {},
        "final": {},
        "unavailable": {},
    }
    with (settings.root / "local-sweep.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for update in DEV_UPDATES:
            qualities: dict[str, Path] = {}
            unavailable = {}
            for arm in CONTROLS:
                path = baseline_quality(settings, arm, update, "dev")
                if path.exists():
                    qualities[arm] = select_control_quality(settings, arm, update, "dev")
                else:
                    unavailable[arm] = f"missing {path}"
            for arm in VARIANTS:
                checkpoint = milestone_checkpoint(settings, arm, update)
                if not checkpoint.exists():
                    unavailable[arm] = f"missing {checkpoint}"
                    continue
                try:
                    validate_checkpoint(checkpoint, arm, resumable=False, expected_update=update)
                except Exception as error:
                    unavailable[arm] = str(error)
                    continue
                qualities[arm] = ensure_quality(
                    settings,
                    input_root=milestone_root(settings, arm, update),
                    output=arm_quality(settings, arm, update, "dev"),
                    arm=arm,
                    split="dev",
                    update=update,
                )
            comparisons = []
            comparison_root = settings.root / "comparisons" / f"u{update:06d}"
            for control in CONTROLS:
                for arm in VARIANTS:
                    if control in qualities and arm in qualities:
                        comparisons.append(
                            ensure_comparison(
                                settings,
                                qualities[control],
                                qualities[arm],
                                comparison_root / f"{control}-vs-{arm}.json",
                            )
                        )
            result["development"][str(update)] = {
                "quality": {arm: str(path) for arm, path in qualities.items()},
                "comparisons": [str(path) for path in comparisons],
                "unavailable": unavailable,
            }

        model_quality: dict[str, Path] = {}
        control_choices: dict[str, CheckpointChoice] = {}
        for arm in CONTROLS:
            try:
                choice, rejected = select_control_checkpoint(settings, arm)
            except FileNotFoundError as error:
                result["unavailable"][f"control-{arm}"] = str(error)
                continue
            result["unavailable"].update(
                {f"control-{arm}-{origin}": reason for origin, reason in rejected.items()}
            )
            if choice.info["update"] != FINAL_UPDATE:
                result["unavailable"][f"control-{arm}-final"] = (
                    f"selected {choice.origin} update {choice.info['update']}"
                )
                continue
            control_choices[arm] = choice
            model_quality[arm] = ensure_control_final_quality(settings, choice)
        result["selected_controls"] = {
            arm: {
                "origin": choice.origin,
                "path": str(choice.path),
                "update": choice.info["update"],
            }
            for arm, choice in control_choices.items()
        }
        cloud_final = {}
        for arm in VARIANTS:
            ready, reason = checkpoint_readiness(
                cloud_checkpoint(settings, arm), arm, FINAL_UPDATE
            )
            cloud_final[arm] = ready
            if not ready:
                result["unavailable"][f"cloud-{arm}"] = reason
        for arm in VARIANTS:
            if cloud_final[arm]:
                model_quality[arm] = ensure_quality(
                    settings,
                    input_root=arm_root(settings, arm),
                    output=arm_quality(settings, arm, FINAL_UPDATE, "final"),
                    arm=arm,
                    split="final",
                    update=FINAL_UPDATE,
                )

        sparse: dict[str, Path] = {}
        routes: dict[str, Path] = {}
        speeds: dict[str, Path] = {}
        for arm in ROUTED:
            if arm not in model_quality:
                continue
            sparse[arm] = select_sparse_quality(settings, arm, model_quality[arm])
            routed_root = (
                control_choices[arm].root if arm == "soe" else arm_root(settings, arm)
            )
            if routed_root == settings.baseline_root:
                result["unavailable"][f"routes-{arm}"] = (
                    "selected final checkpoint is in the read-only baseline root"
                )
                continue
            routes[arm] = select_routes(settings, arm, routed_root)
            if "dense" in control_choices:
                speeds[arm] = select_speed(
                    settings,
                    arm,
                    routed_root=routed_root,
                    dense_root=control_choices["dense"].root,
                )
        comparisons = compare_available_final(settings, model_quality)
        for arm, sparse_path in sparse.items():
            comparisons.append(
                ensure_comparison(
                    settings,
                    model_quality[arm],
                    sparse_path,
                    settings.root / "comparisons/final" / f"{arm}-model-vs-sparse.json",
                )
            )
        result["final"] = {
            "model_quality": {arm: str(path) for arm, path in model_quality.items()},
            "sparse_quality": {arm: str(path) for arm, path in sparse.items()},
            "routes": {arm: str(path) for arm, path in routes.items()},
            "speed": {arm: str(path) for arm, path in speeds.items()},
            "comparisons": [str(path) for path in comparisons],
        }
        if (
            set(model_quality) == set(ALL_ARMS)
            and set(sparse) == set(ROUTED)
            and set(routes) == set(ROUTED)
            and set(speeds) == set(ROUTED)
        ):
            markdown, machine = write_report(
                settings,
                model_quality=model_quality,
                sparse_quality=sparse,
                routes=routes,
                speeds=speeds,
            )
            result["report"] = str(markdown)
            result["json"] = str(machine)
    return result


def preflight_resume(settings: Settings) -> None:
    validate_inputs(settings)
    for arm in CONTROLS:
        select_control_checkpoint(settings, arm)
        for update in DEV_UPDATES:
            select_control_quality(settings, arm, update, "dev")
    for arm in VARIANTS:
        checkpoint = cloud_checkpoint(settings, arm)
        if not checkpoint.exists():
            continue
        info = validate_checkpoint(checkpoint, arm, resumable=True)
        for update in DEV_UPDATES:
            milestone = milestone_checkpoint(settings, arm, update)
            if milestone.exists():
                validate_checkpoint(milestone, arm, resumable=False, expected_update=update)
            elif info["update"] > update:
                raise RuntimeError(f"{checkpoint} passed update {update} without {milestone}")


def run_development(settings: Settings) -> dict[int, dict[str, Path]]:
    results = {}
    for update in DEV_UPDATES:
        qualities = {
            arm: select_control_quality(settings, arm, update, "dev") for arm in CONTROLS
        }
        for arm in VARIANTS:
            milestone = milestone_checkpoint(settings, arm, update)
            if milestone.exists():
                validate_checkpoint(milestone, arm, resumable=False, expected_update=update)
            else:
                ensure_training(settings, arm, update)
                stage_milestone(settings, arm, update)
        for arm in VARIANTS:
            qualities[arm] = ensure_quality(
                settings,
                input_root=milestone_root(settings, arm, update),
                output=arm_quality(settings, arm, update, "dev"),
                arm=arm,
                split="dev",
                update=update,
            )
        comparison_root = settings.root / "comparisons" / f"u{update:06d}"
        for control in CONTROLS:
            for arm in VARIANTS:
                ensure_comparison(
                    settings,
                    qualities[control],
                    qualities[arm],
                    comparison_root / f"{control}-vs-{arm}.json",
                )
        results[update] = qualities
    return results


def run_final(
    settings: Settings,
) -> tuple[dict[str, Path], dict[str, Path], dict[str, Path], dict[str, Path]]:
    control_choices = {
        arm: ensure_control_training(settings, arm) for arm in CONTROLS
    }
    if control_choices["soe"].root == settings.baseline_root:
        control_choices["soe"] = stage_control_for_resume(
            settings, control_choices["soe"]
        )
    for arm in VARIANTS:
        ensure_training(settings, arm, FINAL_UPDATE)
    model_quality = {
        arm: ensure_control_final_quality(settings, choice)
        for arm, choice in control_choices.items()
    }
    for arm in VARIANTS:
        model_quality[arm] = ensure_quality(
            settings,
            input_root=arm_root(settings, arm),
            output=arm_quality(settings, arm, FINAL_UPDATE, "final"),
            arm=arm,
            split="final",
            update=FINAL_UPDATE,
        )
    sparse = {}
    routes = {}
    speeds = {}
    routed_roots = {arm: arm_root(settings, arm) for arm in VARIANTS}
    routed_roots["soe"] = control_choices["soe"].root
    speed_dense_root = (
        settings.dense_root
        if settings.dense_root_explicit
        else control_choices["dense"].root
    )
    for arm in ROUTED:
        sparse[arm] = select_sparse_quality(settings, arm, model_quality[arm])
        routes[arm] = select_routes(settings, arm, routed_roots[arm])
        speeds[arm] = select_speed(
            settings,
            arm,
            routed_root=routed_roots[arm],
            dense_root=speed_dense_root,
        )
    compare_available_final(settings, model_quality)
    for arm in ROUTED:
        ensure_comparison(
            settings,
            model_quality[arm],
            sparse[arm],
            settings.root / "comparisons/final" / f"{arm}-model-vs-sparse.json",
        )
    return model_quality, sparse, routes, speeds


def relative_link(root: Path, path: Path, label: str) -> str:
    target = os.path.relpath(path.resolve(), root.resolve()).replace(os.sep, "/")
    return f"[{label}]({target})"


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.2f}%"


def completed_outputs(
    settings: Settings,
) -> tuple[dict[str, Path], dict[str, Path], dict[str, Path], dict[str, Path]]:
    model_quality = {}
    control_choices = {}
    for arm in CONTROLS:
        choice, _ = select_control_checkpoint(settings, arm)
        if choice.info["update"] != FINAL_UPDATE:
            raise ValueError(
                f"selected {arm} checkpoint is at {choice.info['update']}, "
                f"expected {FINAL_UPDATE}"
            )
        control_choices[arm] = choice
        canonical = baseline_quality(settings, arm, FINAL_UPDATE, "final")
        path = (
            canonical
            if choice.root == settings.baseline_root and canonical.exists()
            else arm_root(settings, arm) / quality_name(arm, FINAL_UPDATE, "final")
        )
        validate_quality(
            path,
            root=choice.root,
            data_root=settings.data_root,
            arm=arm,
            split="final",
            update=FINAL_UPDATE,
        )
        model_quality[arm] = path
    for arm in VARIANTS:
        path = arm_quality(settings, arm, FINAL_UPDATE, "final")
        validate_quality(
            path,
            root=arm_root(settings, arm),
            data_root=settings.data_root,
            arm=arm,
            split="final",
            update=FINAL_UPDATE,
        )
        model_quality[arm] = path
    sparse = {}
    routes = {}
    speeds = {}
    for arm in ROUTED:
        canonical_sparse = baseline_quality(settings, arm, FINAL_UPDATE, "final", sparse=True)
        sparse_path = (
            canonical_sparse
            if (
                arm == "soe"
                and control_choices["soe"].root == settings.baseline_root
                and canonical_sparse.exists()
            )
            else arm_quality(settings, arm, FINAL_UPDATE, "final", sparse=True)
        )
        sparse_root = Path(read_json(model_quality[arm])["root"])
        validate_quality(
            sparse_path,
            root=sparse_root,
            data_root=settings.data_root,
            arm=arm,
            split="final",
            update=FINAL_UPDATE,
            backend="sparse",
            reference=model_quality[arm],
        )
        sparse[arm] = sparse_path
        canonical_routes = settings.baseline_root / "routes-u016512.json"
        routes[arm] = (
            canonical_routes
            if (
                arm == "soe"
                and control_choices["soe"].root == settings.baseline_root
                and canonical_routes.exists()
            )
            else routes_path(settings, arm)
        )
        canonical_speed = settings.baseline_root / "speed-final.json"
        speeds[arm] = (
            canonical_speed
            if (
                arm == "soe"
                and control_choices["soe"].root == settings.baseline_root
                and control_choices["dense"].root == settings.baseline_root
                and canonical_speed.exists()
            )
            else speed_path(settings, arm)
        )
    return model_quality, sparse, routes, speeds


def write_report(
    settings: Settings,
    *,
    model_quality: dict[str, Path],
    sparse_quality: dict[str, Path],
    routes: dict[str, Path],
    speeds: dict[str, Path],
) -> tuple[Path, Path]:
    control_choices = {
        arm: select_control_checkpoint(settings, arm)[0] for arm in CONTROLS
    }
    dev_outputs = 0
    dev_comparisons = 0
    for update in DEV_UPDATES:
        controls = {
            arm: select_control_quality(settings, arm, update, "dev") for arm in CONTROLS
        }
        for arm in VARIANTS:
            path = arm_quality(settings, arm, update, "dev")
            validate_quality(
                path,
                root=milestone_root(settings, arm, update),
                data_root=settings.data_root,
                arm=arm,
                split="dev",
                update=update,
            )
            dev_outputs += 1
            for control in CONTROLS:
                comparison = settings.root / "comparisons" / f"u{update:06d}" / f"{control}-vs-{arm}.json"
                validate_comparison(comparison, controls[control], path)
                dev_comparisons += 1
        dev_outputs += len(controls)

    provenance = {
        "return_request": str(settings.root / "RETURN_LOCAL"),
        "cloud_release_confirmation": "wide_lambda status reports zero OWNED instances",
        "mirrored_checkpoint_pattern": str(settings.root / "<arm>/<arm>.pt"),
        "checkpoint_verification": "torch.load with CPU map_location and mmap=True",
        "replay": str(settings.data_root / "fineweb-followup/base/jan7_d12_replay.npy"),
        "local_microbatch": LOCAL_MICROBATCH,
        "sequences_per_update": 32,
        "tokens_per_sequence": 2_048,
        "targets_per_update": TARGETS_PER_UPDATE,
        "resume_cursor": "historical_step=completed_update//8, lane=completed_update%8",
        "cloud_microbatch_note": "local microbatch 4 preserves the same 65,536 targets per update",
        "selected_controls": {
            arm: {
                "origin": choice.origin,
                "path": str(choice.path),
                "update": choice.info["update"],
            }
            for arm, choice in control_choices.items()
        },
    }
    payload: dict[str, Any] = {
        "status": "complete",
        "schema_version": 1,
        "root": str(settings.root),
        "baseline_root": str(settings.baseline_root),
        "data_root": str(settings.data_root),
        "dense_root": str(control_choices["dense"].root),
        "resume_provenance": provenance,
        "arms": {},
        "coverage": {
            "development_model_quality": {"observed": dev_outputs, "expected": 10},
            "development_comparisons": {"observed": dev_comparisons, "expected": 12},
            "final_model_quality": {"observed": len(model_quality), "expected": 5},
            "separate_sparse_qa": {"observed": len(sparse_quality), "expected": 4},
            "route_shuffle": {"observed": len(routes), "expected": 4},
            "speed_vs_dense": {"observed": len(speeds), "expected": 4},
        },
    }
    rows = []
    for arm in ALL_ARMS:
        if arm in control_choices:
            source = control_choices[arm]
            if source.info["update"] != FINAL_UPDATE:
                raise ValueError(f"selected {arm} checkpoint is not final: {source.path}")
            checkpoint_info = source.info
        else:
            checkpoint_info = validate_checkpoint(
                cloud_checkpoint(settings, arm),
                arm,
                resumable=True,
                expected_update=FINAL_UPDATE,
            )
        quality_path = model_quality[arm]
        quality = read_json(quality_path)
        if quality.get("status") != "complete" or quality.get("checkpoint_update") != FINAL_UPDATE:
            raise ValueError(f"incomplete final model quality: {quality_path}")
        text = quality["text"]
        qa = quality.get("qa") or {}
        tasks = qa.get("tasks", {})
        arm_value: dict[str, Any] = {
            "selected_checkpoint": checkpoint_info,
            "model_quality": str(quality_path.resolve()),
            "evaluated_checkpoint": quality.get("checkpoint"),
            "evaluated_root": quality.get("root"),
            "mean_nll": text.get("mean_nll"),
            "perplexity": text.get("perplexity"),
            "text_targets": text.get("scored_targets"),
            "qa_items": qa.get("items"),
            "qa_normalized_accuracy": {
                task: tasks.get(task, {}).get("normalized", {}).get("accuracy")
                for task in QA_TASKS
            },
        }
        progress_root = (
            control_choices[arm].root if arm in control_choices else arm_root(settings, arm)
        )
        progress_path = progress_root / f"{arm}.json"
        if progress_path.exists():
            progress = read_json(progress_path)
            arm_value["training_progress"] = {
                key: progress.get(key)
                for key in (
                    "arm",
                    "config",
                    "update",
                    "checkpoint_update",
                    "microbatch",
                    "replay",
                    "complete",
                    "stopped",
                    "device",
                )
            }
        qa_cell = "/".join(
            percent(tasks.get(task, {}).get("normalized", {}).get("accuracy"))
            for task in QA_TASKS
        )
        links = [relative_link(settings.root, quality_path, "model")]
        sparse_cell = "n/a"
        route_cell = "n/a"
        speed_cell = "n/a"
        if arm in ROUTED:
            sparse_path = sparse_quality[arm]
            sparse = read_json(sparse_path)
            if sparse.get("status") != "complete" or sparse.get("qa", {}).get("items") != 4_048:
                raise ValueError(f"incomplete sparse QA: {sparse_path}")
            route_path = routes[arm]
            route = read_json(route_path)
            if route.get("update") != FINAL_UPDATE or "cross_document_reassignment" not in route:
                raise ValueError(f"incomplete route shuffle: {route_path}")
            speed_path_value = speeds[arm]
            speed = read_json(speed_path_value)
            if speed.get("status") != "complete" or speed.get("mode") != "final":
                raise ValueError(f"incomplete final speed result: {speed_path_value}")
            ratios = [
                speed["timing"]["contexts"][str(context)]["sparse_over_dense_decode_ratio_mean"]
                for context in (128, 512, 1024)
            ]
            shuffle = route["cross_document_reassignment"].get(
                "reassigned_minus_natural_percent"
            )
            arm_value.update(
                sparse_quality=str(sparse_path.resolve()),
                sparse_qa_items=sparse["qa"]["items"],
                sparse_changed_choices=sparse.get("deployment_reference", {}).get(
                    "changed_choice_count"
                ),
                routes=str(route_path.resolve()),
                route_unique_documents=route.get("unique_documents"),
                route_shuffle_nll_percent=shuffle,
                speed=str(speed_path_value.resolve()),
                speed_device=speed.get("device"),
                speed_coverage=speed.get("coverage"),
                sparse_over_dense_decode_ratio=dict(zip((128, 512, 1024), ratios)),
            )
            sparse_cell = f"{sparse['qa']['items']:,} items"
            route_cell = "n/a" if shuffle is None else f"{shuffle:+.3f}%"
            speed_cell = "/".join(f"{ratio:.3f}x" for ratio in ratios)
            links.extend(
                (
                    relative_link(settings.root, sparse_path, "sparse QA"),
                    relative_link(settings.root, route_path, "routes"),
                    relative_link(settings.root, speed_path_value, "speed"),
                )
            )
        payload["arms"][arm] = arm_value
        rows.append(
            "| "
            + " | ".join(
                (
                    arm,
                    f"{text['mean_nll']:.6f}",
                    f"{text['perplexity']:.3f}",
                    qa_cell,
                    sparse_cell,
                    route_cell,
                    speed_cell,
                    ", ".join(links),
                )
            )
            + " |"
        )

    comparison_root = settings.root / "comparisons/final"
    comparison_names = [
        *(f"dense-vs-{arm}" for arm in ROUTED),
        *(f"soe-vs-{arm}" for arm in VARIANTS),
    ]
    comparison_rows = []
    for name in comparison_names:
        path = comparison_root / f"{name}.json"
        value = read_json(path)
        nll = value.get("nll", {})
        qa = value.get("qa")
        qa_passes = None if qa is None else all(task["passes"] for task in qa.values())
        comparison_rows.append(
            f"| {relative_link(settings.root, path, name)} | {nll['ratio']:.6f} | "
            f"{nll['upper_one_sided_95']:.6f} | {nll['passes']} | {qa_passes} |"
        )
    payload["comparisons"] = {
        name: str((comparison_root / f"{name}.json").resolve()) for name in comparison_names
    }

    json_path = settings.root / "comparison.json"
    markdown_path = settings.root / "comparison.md"
    atomic_json(json_path, payload)
    markdown = "\n".join(
        (
            "# Wide sweep comparison",
            "",
            "All final model evaluations use update 16,512. QA accuracy columns are "
            "ARC-Challenge, ARC-Easy, and OpenBookQA. Speed ratios are sparse decode time "
            "divided by dense decode time at contexts 128, 512, and 1,024. Each speed job "
            "loads both checkpoints in one process on the listed GPU.",
            "",
            "| arm | mean NLL | perplexity | normalized QA | separate sparse QA | route-shuffle NLL delta | sparse/dense decode | artifacts |",
            "| --- | ---: | ---: | --- | ---: | ---: | --- | --- |",
            *rows,
            "",
            "## Paired final comparisons",
            "",
            "| comparison | NLL ratio | upper one-sided 95% | NLL retention | QA retention |",
            "| --- | ---: | ---: | --- | --- |",
            *comparison_rows,
            "",
            "## Coverage",
            "",
            "| evaluation | observed | expected |",
            "| --- | ---: | ---: |",
            f"| development model quality | {dev_outputs} | 10 |",
            f"| development comparisons | {dev_comparisons} | 12 |",
            f"| final model quality | {len(model_quality)} | 5 |",
            f"| separate sparse QA | {len(sparse_quality)} | 4 |",
            f"| final route shuffle | {len(routes)} | 4 |",
            f"| speed versus dense | {len(speeds)} | 4 |",
            "",
            "## Resume provenance",
            "",
            f"Any local resume uses microbatch {LOCAL_MICROBATCH}. Each update consumes "
            f"the same {TARGETS_PER_UPDATE:,} targets from `{provenance['replay']}`. "
            "Each selected local or mirrored resumable checkpoint was loaded with CPU mmap "
            "before use.",
            "",
            f"Machine-readable report: {relative_link(settings.root, json_path, 'comparison.json')}",
            "",
        )
    )
    atomic_text(markdown_path, markdown)
    return markdown_path, json_path


def inspect(settings: Settings) -> None:
    report: dict[str, Any] = {
        "root": str(settings.root),
        "baseline_root": str(settings.baseline_root),
        "data_root": str(settings.data_root),
        "dense_root": str(settings.dense_root),
        "return_requested": (settings.root / "RETURN_LOCAL").exists(),
        "checkpoints": {},
    }
    for arm in ALL_ARMS:
        entries = {}
        candidates = [
            ("cloud", cloud_checkpoint(settings, arm), True, None),
            ("baseline", baseline_checkpoint(settings, arm), True, None),
            *(
                (f"u{update:06d}", milestone_checkpoint(settings, arm, update), False, update)
                for update in DEV_UPDATES
            ),
        ]
        for label, path, resumable, expected_update in candidates:
            if not path.exists():
                entries[label] = {"status": "missing", "path": str(path)}
                continue
            try:
                entries[label] = {
                    "status": "valid",
                    **validate_checkpoint(
                        path,
                        arm,
                        resumable=resumable,
                        expected_update=expected_update,
                    ),
                }
            except Exception as error:
                entries[label] = {
                    "status": "invalid",
                    "path": str(path),
                    "error": str(error),
                }
        if arm in CONTROLS:
            try:
                choice, rejected = select_control_checkpoint(settings, arm)
                entries["selected"] = {
                    "origin": choice.origin,
                    "path": str(choice.path),
                    "update": choice.info["update"],
                    "rejected": rejected,
                }
            except FileNotFoundError as error:
                entries["selected"] = {"error": str(error)}
        report["checkpoints"][arm] = entries
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


def run(settings: Settings, cloud_stopped: bool) -> tuple[Path, Path]:
    if not cloud_stopped:
        raise RuntimeError("run requires --cloud-stopped after wide_lambda reports zero OWNED instances")
    require_baseline_idle(settings)
    require_gpu_idle()
    settings.root.mkdir(parents=True, exist_ok=True)
    with (settings.root / "local-sweep.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight_resume(settings)
        run_development(settings)
        model_quality, sparse, routes, speeds = run_final(settings)
        return write_report(
            settings,
            model_quality=model_quality,
            sparse_quality=sparse,
            routes=routes,
            speeds=speeds,
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""Local failover:
  1. Create {DEFAULT_ROOT}/RETURN_LOCAL.
  2. Wait for each node supervisor to flush its rolling checkpoint, mirror it, and release its instance.
  3. Run wide_lambda status and confirm zero OWNED instances.
  4. Run this script's `run --cloud-stopped` action.

`evaluate-ready` never trains and does not require the cloud to stop. It evaluates only exact
mirrored milestones and final checkpoints while the baseline campaign and local GPU are idle.
Local resume uses microbatch {LOCAL_MICROBATCH}, preserving {TARGETS_PER_UPDATE:,} targets per update.
""",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    common.add_argument("--baseline-root", type=Path, default=DEFAULT_BASELINE)
    common.add_argument("--data-root", type=Path, default=DATA_ROOT)
    common.add_argument(
        "--dense-root",
        type=Path,
        help="optional dense.pt candidate in addition to --baseline-root and ROOT/dense",
    )
    common.add_argument("--python", type=Path, default=Path(sys.executable))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "inspect",
        parents=[common],
        help="verify present checkpoints through torch CPU mmap and show missing work",
    )
    commands.add_parser(
        "evaluate-ready",
        parents=[common],
        help="evaluate only exact mirrored milestones and final checkpoints without training",
    )
    run_parser = commands.add_parser(
        "run",
        parents=[common],
        help="resume variants, fill evaluation gaps, and write the five-arm comparison",
        description=(
            "After creating ROOT/RETURN_LOCAL, wait for every node to flush and release. "
            "Confirm `wide_lambda status` reports zero OWNED instances before running."
        ),
    )
    run_parser.add_argument(
        "--cloud-stopped",
        action="store_true",
        help="confirm wide_lambda status reports zero OWNED instances",
    )
    commands.add_parser(
        "report",
        parents=[common],
        help="rebuild comparison.md and comparison.json from completed outputs without GPU work",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    settings = settings_from(args)
    if args.command == "inspect":
        inspect(settings)
    elif args.command == "evaluate-ready":
        print(json.dumps(evaluate_ready(settings), indent=2, sort_keys=True), flush=True)
    elif args.command == "run":
        markdown, machine = run(settings, args.cloud_stopped)
        print(
            json.dumps(
                {"status": "complete", "report": str(markdown), "json": str(machine)}
            ),
            flush=True,
        )
    else:
        model_quality, sparse, routes, speeds = completed_outputs(settings)
        markdown, machine = write_report(
            settings,
            model_quality=model_quality,
            sparse_quality=sparse,
            routes=routes,
            speeds=speeds,
        )
        print(
            json.dumps(
                {"status": "complete", "report": str(markdown), "json": str(machine)}
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
