"""Prepare and launch wide-model training on one remote GPU node."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time


REMOTE_ROOT = Path("/home/ubuntu/soe-job")
REMOTE_PYTHON = REMOTE_ROOT / "venv/bin/python"
REMOTE_CODE = REMOTE_ROOT / "code"
REMOTE_REPLAY = REMOTE_ROOT / "input/replay.npy"
SSH_KEY = Path.home() / ".ssh/lambda_ai_ed25519"
ARMS = ("dense", "soe", "soe15", "static25", "soe35")
STAGES = (2064, 8256, 16512)
TOKENS_PER_UPDATE = 32 * 2048
PINNED_TORCH = "2.9.1"
TRAINING_SOURCES = (
    Path("nanochat/__init__.py"),
    Path("nanochat/wide_model.py"),
    Path("scripts/wide_train.py"),
    Path("scripts/wide_remote.py"),
)


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _run(command, **kwargs):
    kwargs.setdefault("text", True)
    try:
        return subprocess.run(command, check=True, **kwargs)
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr or exc.stdout or ""
        if isinstance(detail, bytes):
            detail = os.fsdecode(detail)
        raise RuntimeError(
            f"Command failed with exit code {exc.returncode}: {shlex.join(map(str, command))}\n{detail}"
        ) from exc


def _host_name(host):
    if "@" not in host:
        return host
    user, name = host.split("@", 1)
    if user != "ubuntu":
        raise ValueError(f"Lambda transfers require the ubuntu account, not {user!r}")
    return name


def _ssh_base(host, port):
    if not SSH_KEY.is_file():
        raise FileNotFoundError(f"SSH key not found: {SSH_KEY}")
    return [
        "ssh",
        "-i",
        str(SSH_KEY),
        "-p",
        str(port),
        "-l",
        "ubuntu",
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "ServerAliveInterval=30",
        _host_name(host),
    ]


def _ssh(host, port, command, *, capture=True):
    result = _run(
        [*_ssh_base(host, port), shlex.join(map(str, command))],
        capture_output=capture,
    )
    return result.stdout if capture else ""


def _rsync_base(host, port):
    transport = shlex.join(_ssh_base(host, port)[:-1])
    return ["rsync", "-a", "--partial", "-e", transport]


def _git(source, *args, text=True):
    return _run(
        ["git", "-C", str(source), *args],
        capture_output=True,
        text=text,
    ).stdout


def _source_manifest(source, replay):
    source = source.resolve()
    replay = replay.resolve()
    if not (source / ".git").exists():
        raise ValueError(f"--source is not a Git checkout: {source}")
    paths = list(TRAINING_SOURCES)
    mismatches = []
    for relative in paths:
        path = source / relative
        try:
            head_blob = _git(source, "rev-parse", f"HEAD:{relative.as_posix()}").strip()
        except RuntimeError:
            mismatches.append(f"{relative}: not committed at HEAD")
            continue
        worktree_blob = _git(source, "hash-object", str(path)).strip() if path.is_file() else None
        if worktree_blob != head_blob:
            mismatches.append(f"{relative}: working bytes differ from HEAD")
    if mismatches:
        raise RuntimeError(
            "Commit the deployment training sources before prepare:\n" + "\n".join(mismatches)
        )
    entries = []
    tree = hashlib.sha256()
    for relative in sorted(paths, key=lambda item: item.as_posix()):
        path = source / relative
        if not path.is_file():
            raise FileNotFoundError(f"Tracked source file is absent: {path}")
        digest = _sha256(path)
        size = path.stat().st_size
        name = relative.as_posix()
        entries.append({"path": name, "bytes": size, "sha256": digest})
        tree.update(name.encode())
        tree.update(b"\0")
        tree.update(str(size).encode())
        tree.update(b"\0")
        tree.update(digest.encode())
        tree.update(b"\n")
    replay_shape = None
    replay_dtype = None
    try:
        import numpy as np

        array = np.load(replay, mmap_mode="r")
        replay_shape = list(array.shape)
        replay_dtype = str(array.dtype)
    except ImportError:
        pass
    return {
        "schema": 1,
        "created_at": _now(),
        "git_head": _git(source, "rev-parse", "HEAD").strip(),
        "source_tree_sha256": tree.hexdigest(),
        "source_files": entries,
        "replay": {
            "path": "input/replay.npy",
            "bytes": replay.stat().st_size,
            "sha256": _sha256(replay),
            "shape": replay_shape,
            "dtype": replay_dtype,
        },
        "requirements": {"python": ">=3.10", "torch": PINNED_TORCH},
    }, paths


def _active_remote_guard(host, port):
    script = (
        f"set -eu; root={shlex.quote(str(REMOTE_ROOT))}; "
        "for file in \"$root\"/results/*/trainer.pid; do "
        "[ -e \"$file\" ] || continue; pid=$(cat \"$file\"); "
        "cmd=$(tr '\\0' ' ' < \"/proc/$pid/cmdline\" 2>/dev/null || true); "
        "if echo \"$cmd\" | grep -q 'scripts/wide_train.py'; then "
        "echo \"active trainer pid $pid from $file\" >&2; exit 73; fi; done"
    )
    _run([*_ssh_base(host, port), "bash -lc " + shlex.quote(script)], capture_output=True)


def prepare(args):
    for executable in ("git", "ssh", "rsync"):
        if shutil.which(executable) is None:
            raise RuntimeError(f"Required local executable is missing: {executable}")
    manifest, paths = _source_manifest(args.source, args.replay)
    _active_remote_guard(args.host, args.port)
    setup = [
        "bash",
        "-lc",
        (
            f"set -eu; root={shlex.quote(str(REMOTE_ROOT))}; "
            'rm -rf "$root/code.next"; '
            'mkdir -p "$root/code.next" "$root/input" "$root/results"; '
            f'python3 -m venv --system-site-packages "$root/venv"'
        ),
    ]
    _ssh(args.host, args.port, setup)
    with tempfile.TemporaryDirectory(prefix="wide-remote-") as directory:
        temporary = Path(directory)
        file_list = temporary / "files"
        file_list.write_bytes(b"\0".join(os.fsencode(path.as_posix()) for path in paths) + b"\0")
        manifest_path = temporary / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        _run(
            [
                *_rsync_base(args.host, args.port),
                "--from0",
                f"--files-from={file_list}",
                str(args.source.resolve()) + "/",
                f"{_host_name(args.host)}:{REMOTE_ROOT}/code.next/",
            ],
            capture_output=True,
        )
        _run(
            [
                *_rsync_base(args.host, args.port),
                str(manifest_path),
                f"{_host_name(args.host)}:{REMOTE_ROOT}/manifest.next.json",
            ],
            capture_output=True,
        )
        _run(
            [
                *_rsync_base(args.host, args.port),
                "--checksum",
                str(args.replay.resolve()),
                f"{_host_name(args.host)}:{REMOTE_REPLAY}",
            ],
            capture_output=True,
        )
    runtime_setup = """set -eu
root=/home/ubuntu/soe-job
mkdir -p "$root"; test -x "$root/venv/bin/python" || python3 -m venv --system-site-packages "$root/venv"
if "$root/venv/bin/python" -c 'import torch;assert torch.__version__.split("+")[0]=="2.9.1"' 2>/dev/null; then exit 0; fi
if command -v uv >/dev/null; then uv pip install --python "$root/venv/bin/python" --index-url https://download.pytorch.org/whl/cu128 'torch==2.9.1'
else "$root/venv/bin/python" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 'torch==2.9.1'; fi
"$root/venv/bin/python" -c 'import torch;print(torch.__version__,torch.cuda.is_available())'"""
    _ssh(args.host, args.port, ["bash", "-c", runtime_setup])
    verification = _ssh(
        args.host,
        args.port,
        [
            str(REMOTE_PYTHON),
            str(REMOTE_ROOT / "code.next/scripts/wide_remote.py"),
            "_verify-prepare",
            "--manifest",
            str(REMOTE_ROOT / "manifest.next.json"),
            "--code",
            str(REMOTE_ROOT / "code.next"),
        ],
    )
    swap = [
        "bash",
        "-lc",
        (
            f"set -eu; root={shlex.quote(str(REMOTE_ROOT))}; "
            'rm -rf "$root/code"; '
            'mv "$root/code.next" "$root/code"; '
            'mv "$root/manifest.next.json" "$root/manifest.json"'
        ),
    ]
    _ssh(args.host, args.port, swap)
    result = json.loads(verification)
    result.update({
        "command": "prepare",
        "host": args.host,
        "remote_root": str(REMOTE_ROOT),
        "git_head": manifest["git_head"],
        "source_tree_sha256": manifest["source_tree_sha256"],
        "replay_sha256": manifest["replay"]["sha256"],
    })
    print(json.dumps(result, sort_keys=True))


def _verify_prepare(args):
    manifest = json.loads(args.manifest.read_text())
    failures = []
    tree = hashlib.sha256()
    for entry in manifest["source_files"]:
        path = args.code / entry["path"]
        digest = _sha256(path) if path.is_file() else None
        if digest != entry["sha256"] or (path.is_file() and path.stat().st_size != entry["bytes"]):
            failures.append(entry["path"])
        tree.update(entry["path"].encode())
        tree.update(b"\0")
        tree.update(str(entry["bytes"]).encode())
        tree.update(b"\0")
        tree.update(entry["sha256"].encode())
        tree.update(b"\n")
    if failures:
        raise RuntimeError(f"Source SHA-256 verification failed: {failures}")
    if tree.hexdigest() != manifest["source_tree_sha256"]:
        raise RuntimeError("Source tree SHA-256 does not match the manifest")
    replay = REMOTE_ROOT / manifest["replay"]["path"]
    if replay.stat().st_size != manifest["replay"]["bytes"] or _sha256(replay) != manifest["replay"]["sha256"]:
        raise RuntimeError("Replay SHA-256 verification failed")
    import numpy as np
    import torch

    replay_array = np.load(replay, mmap_mode="r")
    if replay_array.shape != (8, 2064, 32 * 2048 + 1) or replay_array.dtype != np.uint16:
        raise RuntimeError(f"Unexpected replay contract: {replay_array.shape}, {replay_array.dtype}")
    public_torch = torch.__version__.split("+")[0]
    if public_torch != PINNED_TORCH:
        raise RuntimeError(f"Torch {PINNED_TORCH} is required, found {torch.__version__}")
    if sys.version_info < (3, 10):
        raise RuntimeError(f"Python >=3.10 is required, found {sys.version}")
    if not torch.cuda.is_available():
        raise RuntimeError("The remote Torch installation cannot access CUDA")
    print(json.dumps({
        "verified": True,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "numpy": np.__version__,
        "cuda_device": torch.cuda.get_device_name(),
        "cuda_total_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
    }))


def _candidate_from_output(microbatch, records, elapsed, stderr, returncode):
    result = {
        "microbatch": microbatch,
        "accumulations": 32 // microbatch,
        "elapsed_seconds": elapsed,
        "returncode": returncode,
    }
    if returncode:
        result.update({
            "status": "oom" if "out of memory" in stderr.lower() else "failed",
            "stderr": stderr,
        })
        return result
    timed = records[1:]
    if len(timed) < 2:
        result.update({"status": "insufficient_timing", "records": records})
        return result
    seconds = [float(record["step_seconds"]) for record in timed]
    mean_seconds = statistics.mean(seconds)
    final = records[-1]
    checkpoint_seconds = final.get("checkpoint_seconds")
    if checkpoint_seconds is None:
        checkpoint_seconds = max(0.0, float(final["run_seconds"]) - sum(
            float(record["step_seconds"]) for record in records
        ))
    save_every = max(1, round(max(mean_seconds, 750.0 - checkpoint_seconds) / mean_seconds))
    interval_seconds = save_every * mean_seconds + checkpoint_seconds
    effective_rate = TOKENS_PER_UPDATE * save_every / interval_seconds
    result.update({
        "status": "fit",
        "timed_step_seconds": seconds,
        "mean_step_seconds": mean_seconds,
        "stdev_step_seconds": statistics.stdev(seconds) if len(seconds) > 1 else 0.0,
        "raw_targets_per_second": TOKENS_PER_UPDATE / mean_seconds,
        "checkpoint_seconds": checkpoint_seconds,
        "recommended_save_every": save_every,
        "checkpoint_interval_seconds": interval_seconds,
        "effective_targets_per_second": effective_rate,
        "peak_allocated_gib": final.get("peak_allocated_gib"),
        "peak_reserved_gib": final.get("peak_reserved_gib"),
    })
    return result


def _pilot_worker(args):
    import torch

    started = time.monotonic()
    deadline = started + args.max_minutes * 60
    candidates = []
    previous_elapsed = None
    pilot_root = REMOTE_ROOT / "pilot" / args.arm
    pilot_root.mkdir(parents=True, exist_ok=True)
    for index, microbatch in enumerate(args.microbatches):
        remaining = deadline - time.monotonic()
        if index >= 2 and previous_elapsed is not None and remaining < previous_elapsed * 1.1:
            candidates.append({
                "microbatch": microbatch,
                "status": "skipped_time_cap",
                "remaining_seconds": max(0.0, remaining),
                "projected_seconds": previous_elapsed,
            })
            continue
        candidate_root = pilot_root / f"mb{microbatch}"
        shutil.rmtree(candidate_root, ignore_errors=True)
        command = [
            str(REMOTE_PYTHON),
            "-u",
            str(REMOTE_CODE / "scripts/wide_train.py"),
            "--arm",
            args.arm,
            "--until",
            str(args.warm_updates + args.timed_updates),
            "--root",
            str(candidate_root),
            "--replay",
            str(REMOTE_REPLAY),
            "--microbatch",
            str(microbatch),
            "--save-every",
            "16512",
        ]
        candidate_started = time.monotonic()
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        timed_out = False
        try:
            stdout, stderr = process.communicate(timeout=max(1.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
            process.send_signal(2)
            try:
                stdout, stderr = process.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate()
        elapsed = time.monotonic() - candidate_started
        records = []
        for line in stdout.splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and "step_seconds" in record:
                records.append(record)
        if timed_out:
            candidates.append({
                "microbatch": microbatch,
                "status": "timed_out",
                "elapsed_seconds": elapsed,
                "completed_updates": len(records),
                "stderr": stderr,
            })
        else:
            candidates.append(_candidate_from_output(
                microbatch, records[args.warm_updates - 1:], elapsed, stderr, process.returncode,
            ))
        shutil.rmtree(candidate_root, ignore_errors=True)
        torch.cuda.empty_cache()
        previous_elapsed = elapsed
    shutil.rmtree(pilot_root, ignore_errors=True)
    fit = [candidate for candidate in candidates if candidate["status"] == "fit"]
    if not fit:
        raise RuntimeError(json.dumps({"error": "No microbatch completed the pilot", "candidates": candidates}))
    selected = max(fit, key=lambda candidate: candidate["effective_targets_per_second"])
    payload = {
        "schema": 1,
        "created_at": _now(),
        "arm": args.arm,
        "warm_updates": args.warm_updates,
        "timed_updates": args.timed_updates,
        "tokens_per_update": TOKENS_PER_UPDATE,
        "max_minutes": args.max_minutes,
        "elapsed_seconds": time.monotonic() - started,
        "cuda_device": torch.cuda.get_device_name(),
        "cuda_total_gib": torch.cuda.get_device_properties(0).total_memory / 2**30,
        "candidates": candidates,
        "selected_microbatch": selected["microbatch"],
        "selected_effective_targets_per_second": selected["effective_targets_per_second"],
        "recommended_save_every": selected["recommended_save_every"],
    }
    _atomic_json(REMOTE_ROOT / f"pilot-{args.arm}.json", payload)
    print(json.dumps(payload, sort_keys=True))


def pilot(args):
    output = _ssh(
        args.host,
        args.port,
        [
            str(REMOTE_PYTHON),
            str(REMOTE_CODE / "scripts/wide_remote.py"),
            "_pilot-worker",
            "--arm",
            args.arm,
            "--microbatches",
            *map(str, args.microbatches),
            "--warm-updates",
            str(args.warm_updates),
            "--timed-updates",
            str(args.timed_updates),
            "--max-minutes",
            str(args.max_minutes),
        ],
    )
    payload = json.loads(output)
    payload.update({"command": "pilot", "host": args.host})
    print(json.dumps(payload, sort_keys=True))


def _checkpoint_metadata(path, arm):
    import torch

    sys.path.insert(0, str(REMOTE_CODE))
    from nanochat.wide_model import wide_model_config

    payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    required = {"model", "optimizer", "update", "arm", "rng", "replay_cursor"}
    missing = sorted(required.difference(payload))
    if missing:
        raise ValueError(f"Checkpoint lacks fields: {missing}")
    if payload["arm"] != arm:
        raise ValueError(f"Checkpoint arm {payload['arm']!r} does not match {arm!r}")
    update = payload["update"]
    if not isinstance(update, int) or update < 0:
        raise ValueError(f"Invalid checkpoint update: {update!r}")
    cursor = {"historical_step": update // 8, "lane": update % 8}
    if payload["replay_cursor"] != cursor:
        raise ValueError("Checkpoint replay cursor does not match its update")
    expected_config = wide_model_config(arm).__dict__.copy()
    if "config" in payload:
        if payload["config"] != expected_config:
            raise ValueError("Checkpoint config does not match the requested arm")
    elif arm not in {"dense", "soe"}:
        raise ValueError(f"Checkpoint for {arm!r} lacks model config")
    return {"update": update, "replay_cursor": cursor, "config": payload.get("config")}


def _pid_active(pid, arm):
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return False
    return "scripts/wide_train.py" in command and f"--arm {arm}" in command


def _start_worker(args):
    result_root = REMOTE_ROOT / "results" / args.arm
    result_root.mkdir(parents=True, exist_ok=True)
    checkpoint = result_root / f"{args.arm}.pt"
    progress = result_root / f"{args.arm}.json"
    metadata_path = result_root / "remote.json"
    pid_path = result_root / "trainer.pid"
    stop_path = result_root / "stop.requested"
    log_path = result_root / "trainer.log"
    if pid_path.exists():
        try:
            pid = int(pid_path.read_text().strip())
        except ValueError:
            pid = -1
        if _pid_active(pid, args.arm):
            raise RuntimeError(f"Trainer for {args.arm} is already running as PID {pid}")
        pid_path.unlink(missing_ok=True)

    incoming = Path(args.checkpoint_incoming) if args.checkpoint_incoming else None
    incoming_metadata = None
    fresh_paths = ()
    if args.mode == "fresh":
        if incoming:
            raise ValueError("--checkpoint cannot be combined with --fresh")
        fresh_paths = (
            checkpoint,
            checkpoint.with_suffix(".pt.tmp"),
            progress,
            metadata_path,
            pid_path,
            stop_path,
        )
        update = 0
        cursor = {"historical_step": 0, "lane": 0}
        previous = None
    else:
        if incoming:
            try:
                if checkpoint.exists():
                    raise RuntimeError("Remote checkpoint already exists; omit --checkpoint and reuse it")
                if _sha256(incoming) != args.checkpoint_sha256:
                    raise RuntimeError("Staged checkpoint SHA-256 verification failed")
                incoming_metadata = _checkpoint_metadata(incoming, args.arm)
                os.replace(incoming, checkpoint)
            finally:
                incoming.unlink(missing_ok=True)
        if not checkpoint.exists():
            raise FileNotFoundError(f"No remote checkpoint to resume: {checkpoint}")
        checkpoint_state = _checkpoint_metadata(checkpoint, args.arm)
        update = checkpoint_state["update"]
        cursor = checkpoint_state["replay_cursor"]
        previous = json.loads(metadata_path.read_text()) if metadata_path.exists() else None
    if update >= args.until:
        raise ValueError(f"Checkpoint update {update} is not before requested stage {args.until}")

    pilot_path = REMOTE_ROOT / f"pilot-{args.arm}.json"
    pilot = json.loads(pilot_path.read_text()) if pilot_path.exists() else None
    if update:
        recorded_microbatch = previous.get("microbatch") if previous else 4
        if args.microbatch is not None and args.microbatch != recorded_microbatch:
            raise ValueError(
                f"Resume must keep microbatch {recorded_microbatch}; requested {args.microbatch}"
            )
        microbatch = recorded_microbatch
    else:
        if args.microbatch is not None:
            microbatch = args.microbatch
        elif pilot is not None:
            microbatch = pilot["selected_microbatch"]
        else:
            raise ValueError("Pass a tested --microbatch when no arm pilot artifact exists")
    if microbatch not in (1, 2, 4, 8, 16, 32) or 32 % microbatch:
        raise ValueError(f"Microbatch must divide 32, found {microbatch}")

    if previous is not None:
        save_every = previous["save_every"]
        if args.save_every is not None and args.save_every != save_every:
            raise ValueError(f"Resume must keep save interval {save_every}; requested {args.save_every}")
    elif args.save_every is not None:
        save_every = args.save_every
    else:
        if pilot is None:
            raise ValueError("Pass calibrated --save-every when no arm pilot artifact exists")
        matching = next(
            (
                candidate for candidate in pilot["candidates"]
                if candidate["microbatch"] == microbatch and candidate["status"] == "fit"
            ),
            None,
        )
        if matching is None:
            raise ValueError(f"Pilot has no successful timing for microbatch {microbatch}")
        save_every = matching["recommended_save_every"]
    for path in fresh_paths:
        path.unlink(missing_ok=True)
    stop_path.unlink(missing_ok=True)
    command = [
        str(REMOTE_PYTHON),
        "-u",
        str(REMOTE_CODE / "scripts/wide_train.py"),
        "--arm",
        args.arm,
        "--until",
        str(args.until),
        "--root",
        str(result_root),
        "--replay",
        str(REMOTE_REPLAY),
        "--microbatch",
        str(microbatch),
        "--save-every",
        str(save_every),
        "--stop-file",
        str(stop_path),
    ]
    manifest = json.loads((REMOTE_ROOT / "manifest.json").read_text())
    metadata = {
        "schema": 1,
        "started_at": _now(),
        "arm": args.arm,
        "until": args.until,
        "mode": args.mode,
        "microbatch": microbatch,
        "accumulations": 32 // microbatch,
        "sequences_per_update": 32,
        "sequence_length": 2048,
        "tokens_per_update": TOKENS_PER_UPDATE,
        "save_every": save_every,
        "initial_update": update,
        "initial_replay_cursor": cursor,
        "git_head": manifest["git_head"],
        "source_tree_sha256": manifest["source_tree_sha256"],
        "replay_sha256": manifest["replay"]["sha256"],
        "checkpoint_sha256": args.checkpoint_sha256 if incoming_metadata else None,
        "command": command,
        "checkpoint": str(checkpoint),
        "progress": str(progress),
        "pid_file": str(pid_path),
        "stop_file": str(stop_path),
        "log": str(log_path),
    }
    _atomic_json(metadata_path, metadata)
    log_mode = "w" if args.mode == "fresh" else "a"
    with log_path.open(log_mode) as log:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    pid_path.write_text(f"{process.pid}\n")
    metadata["pid"] = process.pid
    _atomic_json(metadata_path, metadata)
    time.sleep(1)
    returncode = process.poll()
    if returncode is not None:
        pid_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Trainer exited immediately with code {returncode}:\n{log_path.read_text()}"
        )
    print(json.dumps(metadata, sort_keys=True))


def _remote_has_checkpoint(host, port, arm):
    path = REMOTE_ROOT / "results" / arm / f"{arm}.pt"
    command = ["bash", "-lc", f"test -e {shlex.quote(str(path))}"]
    result = subprocess.run(
        [*_ssh_base(host, port), shlex.join(command)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return result.returncode == 0


def start(args):
    incoming = None
    checkpoint_sha = None
    if args.checkpoint:
        if args.mode != "resume":
            raise ValueError("--checkpoint requires --resume")
        if _remote_has_checkpoint(args.host, args.port, args.arm):
            raise RuntimeError("Remote arm checkpoint already exists; omit --checkpoint to reuse it")
        checkpoint_sha = _sha256(args.checkpoint)
        incoming = REMOTE_ROOT / "results" / args.arm / f"{args.arm}.pt.incoming"
        _ssh(args.host, args.port, ["mkdir", "-p", str(incoming.parent)])
        _run(
            [
                *_rsync_base(args.host, args.port),
                "--checksum",
                str(args.checkpoint.resolve()),
                f"{_host_name(args.host)}:{incoming}",
            ],
            capture_output=True,
        )
    remote_command = [
        str(REMOTE_PYTHON),
        str(REMOTE_CODE / "scripts/wide_remote.py"),
        "_start-worker",
        "--arm",
        args.arm,
        "--until",
        str(args.until),
        "--mode",
        args.mode,
    ]
    if args.microbatch is not None:
        remote_command.extend(["--microbatch", str(args.microbatch)])
    if args.save_every is not None:
        remote_command.extend(["--save-every", str(args.save_every)])
    if incoming:
        remote_command.extend([
            "--checkpoint-incoming",
            str(incoming),
            "--checkpoint-sha256",
            checkpoint_sha,
        ])
    payload = json.loads(_ssh(args.host, args.port, remote_command))
    result_root = REMOTE_ROOT / "results" / args.arm
    ssh = _ssh_base(args.host, args.port)
    status_script = (
        f"pid=$(cat {shlex.quote(str(result_root / 'trainer.pid'))}); "
        "cmd=$(tr '\\0' ' ' < \"/proc/$pid/cmdline\" 2>/dev/null || true); "
        "if echo \"$cmd\" | grep -q 'scripts/wide_train.py'; then echo running; else echo stopped; fi; "
        f"cat {shlex.quote(str(result_root / f'{args.arm}.json'))} 2>/dev/null || true"
    )
    payload.update({
        "command": "start",
        "host": args.host,
        "status_command": shlex.join([*ssh, "bash -lc " + shlex.quote(status_script)]),
        "log_command": shlex.join([*ssh, "tail -n 40 " + shlex.quote(str(result_root / "trainer.log"))]),
        "stop_command": shlex.join([*ssh, "touch " + shlex.quote(str(result_root / "stop.requested"))]),
    })
    print(json.dumps(payload, sort_keys=True))


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare_parser = subparsers.add_parser("prepare", help="deploy committed code and one verified replay")
    prepare_parser.add_argument("host")
    prepare_parser.add_argument("--port", type=int, default=22)
    prepare_parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    prepare_parser.add_argument(
        "--replay",
        type=Path,
        default=Path("/mnt/d/nanochat-experts/fineweb-followup/base/jan7_d12_replay.npy"),
    )
    prepare_parser.set_defaults(function=prepare)

    pilot_parser = subparsers.add_parser("pilot", help="benchmark complete production updates")
    pilot_parser.add_argument("host")
    pilot_parser.add_argument("--port", type=int, default=22)
    pilot_parser.add_argument("--arm", choices=ARMS, required=True)
    pilot_parser.add_argument("--microbatches", type=int, nargs="+", default=(4, 8, 16))
    pilot_parser.add_argument("--warm-updates", type=int, default=1)
    pilot_parser.add_argument("--timed-updates", type=int, default=3)
    pilot_parser.add_argument("--max-minutes", type=float, default=45)
    pilot_parser.set_defaults(function=pilot)

    start_parser = subparsers.add_parser("start", help="start one detached stage")
    start_parser.add_argument("host")
    start_parser.add_argument("--port", type=int, default=22)
    start_parser.add_argument("--arm", choices=ARMS, required=True)
    start_parser.add_argument("--until", type=int, choices=STAGES, required=True)
    mode = start_parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fresh", dest="mode", action="store_const", const="fresh")
    mode.add_argument("--resume", dest="mode", action="store_const", const="resume")
    start_parser.add_argument("--microbatch", type=int)
    start_parser.add_argument("--save-every", type=int)
    start_parser.add_argument("--checkpoint", type=Path)
    start_parser.set_defaults(function=start)

    verify_parser = subparsers.add_parser("_verify-prepare", help=argparse.SUPPRESS)
    verify_parser.add_argument("--manifest", type=Path, required=True)
    verify_parser.add_argument("--code", type=Path, required=True)
    verify_parser.set_defaults(function=_verify_prepare)

    worker_parser = subparsers.add_parser("_pilot-worker", help=argparse.SUPPRESS)
    worker_parser.add_argument("--arm", choices=ARMS, required=True)
    worker_parser.add_argument("--microbatches", type=int, nargs="+", required=True)
    worker_parser.add_argument("--warm-updates", type=int, required=True)
    worker_parser.add_argument("--timed-updates", type=int, required=True)
    worker_parser.add_argument("--max-minutes", type=float, required=True)
    worker_parser.set_defaults(function=_pilot_worker)

    remote_start = subparsers.add_parser("_start-worker", help=argparse.SUPPRESS)
    remote_start.add_argument("--arm", choices=ARMS, required=True)
    remote_start.add_argument("--until", type=int, choices=STAGES, required=True)
    remote_start.add_argument("--mode", choices=("fresh", "resume"), required=True)
    remote_start.add_argument("--microbatch", type=int)
    remote_start.add_argument("--save-every", type=int)
    remote_start.add_argument("--checkpoint-incoming")
    remote_start.add_argument("--checkpoint-sha256")
    remote_start.set_defaults(function=_start_worker)
    return parser


def _validate_args(args, parser):
    if args.command == "pilot":
        if args.warm_updates != 1:
            parser.error("pilot currently requires exactly one warm update")
        if args.timed_updates < 2:
            parser.error("pilot requires at least two consecutive timed updates")
        if args.max_minutes <= 0:
            parser.error("--max-minutes must be positive")
        if any(microbatch <= 0 or 32 % microbatch for microbatch in args.microbatches):
            parser.error("every pilot microbatch must divide 32")
        if 4 not in args.microbatches or 8 not in args.microbatches:
            parser.error("pilot must test microbatches 4 and 8")
    elif args.command == "start":
        if args.checkpoint and not args.checkpoint.is_file():
            parser.error(f"checkpoint not found: {args.checkpoint}")
        if args.microbatch is not None and (args.microbatch <= 0 or 32 % args.microbatch):
            parser.error("--microbatch must divide 32")
        if args.save_every is not None and args.save_every <= 0:
            parser.error("--save-every must be positive")
    elif args.command == "_pilot-worker":
        if args.warm_updates != 1 or args.timed_updates < 2 or args.max_minutes <= 0:
            parser.error("invalid pilot worker bounds")


if __name__ == "__main__":
    argument_parser = build_parser()
    arguments = argument_parser.parse_args()
    _validate_args(arguments, argument_parser)
    try:
        arguments.function(arguments)
    except Exception as exc:
        print(json.dumps({"command": arguments.command, "error": str(exc)}), file=sys.stderr)
        raise SystemExit(1) from exc
