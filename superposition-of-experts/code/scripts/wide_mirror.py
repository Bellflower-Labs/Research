"""Mirror a cloud wide-training checkpoint to a local resumable checkpoint."""

import argparse
from collections.abc import Mapping
from dataclasses import asdict
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid

import torch

from nanochat.wide_model import ARM_CONFIGS


REMOTE_SNAPSHOT = r"""
import json
import os
from pathlib import Path
import sys
import torch

source = Path(sys.argv[1])
snapshot = Path(sys.argv[2])
arm = sys.argv[3]
config = json.loads(sys.argv[4])

try:
    snapshot.unlink(missing_ok=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    if source.parent != snapshot.parent:
        raise ValueError("snapshot must share the checkpoint directory")
    os.link(source, snapshot)
    payload = torch.load(snapshot, map_location="cpu", mmap=True, weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint is not a dictionary")
    if payload.get("arm") != arm:
        raise ValueError(f"checkpoint arm {payload.get('arm')!r} does not match {arm!r}")
    if payload.get("config") != config:
        raise ValueError("checkpoint config does not match the requested arm")
    update = payload.get("update")
    if isinstance(update, bool) or not isinstance(update, int) or update < 0:
        raise ValueError("checkpoint update is not a non-negative integer")
    cursor = {"historical_step": update // 8, "lane": update % 8}
    if payload.get("replay_cursor") != cursor:
        raise ValueError("checkpoint replay cursor does not match its completed update")
    model = payload.get("model")
    if not isinstance(model, dict) or not model:
        raise ValueError("checkpoint has no model state")
    optimizer = payload.get("optimizer")
    if not isinstance(optimizer, dict) or "state" not in optimizer or "param_groups" not in optimizer:
        raise ValueError("checkpoint has no optimizer state")
    rng = payload.get("rng")
    if not isinstance(rng, dict) or "cpu" not in rng:
        raise ValueError("checkpoint has no CPU RNG state")
    size = snapshot.stat().st_size
    del payload
    print(json.dumps({"update": update, "cursor": cursor, "size": size}), flush=True)
except BaseException:
    snapshot.unlink(missing_ok=True)
    raise
"""

REMOTE_UNLINK = r"""
from pathlib import Path
import sys

Path(sys.argv[1]).unlink(missing_ok=True)
"""


class MirrorError(RuntimeError):
    pass


class StopRequested(Exception):
    pass


def checkpoint_header(
    path,
    arm,
    config,
    expected_update=None,
    expected_size=None,
    allow_legacy_config=False,
):
    try:
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    except Exception as error:
        raise MirrorError(f"cannot load checkpoint {path}: {error}") from error
    try:
        if not isinstance(payload, dict):
            raise MirrorError(f"{path} is not a checkpoint dictionary")
        if payload.get("arm") != arm:
            raise MirrorError(f"{path} has arm {payload.get('arm')!r}, expected {arm!r}")
        legacy_config = allow_legacy_config and arm in {"dense", "soe"} and "config" not in payload
        if not legacy_config and payload.get("config") != config:
            raise MirrorError(f"{path} has the wrong model config for {arm!r}")
        update = payload.get("update")
        if isinstance(update, bool) or not isinstance(update, int) or update < 0:
            raise MirrorError(f"{path} has an invalid update")
        cursor = {"historical_step": update // 8, "lane": update % 8}
        if payload.get("replay_cursor") != cursor:
            raise MirrorError(f"{path} replay cursor does not match update {update}")
        model = payload.get("model")
        if not isinstance(model, Mapping) or not model:
            raise MirrorError(f"{path} has no model state")
        optimizer = payload.get("optimizer")
        if not isinstance(optimizer, Mapping) or not {"state", "param_groups"} <= optimizer.keys():
            raise MirrorError(f"{path} has no optimizer state")
        rng = payload.get("rng")
        if not isinstance(rng, Mapping) or "cpu" not in rng:
            raise MirrorError(f"{path} has no CPU RNG state")
        if expected_update is not None and update != expected_update:
            raise MirrorError(f"{path} has update {update}, expected {expected_update}")
        size = path.stat().st_size
        if expected_size is not None and size != expected_size:
            raise MirrorError(f"{path} has {size} bytes, expected {expected_size}")
        return {"update": update, "cursor": cursor, "size": size}
    finally:
        del payload


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}, sort_keys=True), flush=True)


def stopped(stop_event, stop_file):
    return stop_event.is_set() or stop_file is not None and stop_file.exists()


def wait_or_stop(seconds, stop_event, stop_file):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if stopped(stop_event, stop_file):
            raise StopRequested
        stop_event.wait(min(0.2, max(0.0, deadline - time.monotonic())))


def run_interruptibly(command, stop_event, stop_file, timeout=None, capture=False):
    process = subprocess.Popen(
        command,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
    )
    started = time.monotonic()
    try:
        while process.poll() is None:
            if stopped(stop_event, stop_file):
                raise StopRequested
            if timeout is not None and time.monotonic() - started >= timeout:
                raise subprocess.TimeoutExpired(command, timeout)
            stop_event.wait(0.2)
        stdout, stderr = process.communicate()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command, stdout, stderr)
        return stdout
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise


def ssh_base(args):
    return [
        "ssh",
        "-i", str(args.identity),
        "-o", "BatchMode=yes",
        "-o", "IdentitiesOnly=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "UserKnownHostsFile=~/.ssh/known_hosts",
        "-o", f"ConnectTimeout={args.connect_timeout}",
        "-o", "ConnectionAttempts=1",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=2",
        "ubuntu@" + args.host,
    ]


def remote_python_command(args, program, *arguments):
    remote = [args.remote_python, "-c", program, *map(str, arguments)]
    return [*ssh_base(args), shlex.join(remote)]


def create_remote_snapshot(args, remote_source, remote_snapshot, config, stop_event):
    command = remote_python_command(
        args,
        REMOTE_SNAPSHOT,
        remote_source,
        remote_snapshot,
        args.arm,
        json.dumps(config, sort_keys=True),
    )
    output = run_interruptibly(
        command,
        stop_event,
        args.stop_file,
        timeout=args.command_timeout,
        capture=True,
    )
    try:
        header = json.loads(output.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as error:
        raise MirrorError(f"remote checkpoint validator returned invalid output: {output!r}") from error
    if not isinstance(header.get("update"), int) or not isinstance(header.get("size"), int):
        raise MirrorError(f"remote checkpoint validator returned invalid metadata: {header!r}")
    return header


def cleanup_remote_snapshot(args, remote_snapshot, stop_event):
    command = remote_python_command(args, REMOTE_UNLINK, remote_snapshot)
    run_interruptibly(
        command,
        threading.Event(),
        None,
        timeout=min(args.command_timeout, 10),
        capture=True,
    )


def transfer_snapshot(args, remote_snapshot, temporary, stop_event):
    ssh_transport = shlex.join(ssh_base(args)[:-1])
    remote_arg = f"ubuntu@{args.host}:{shlex.quote(str(remote_snapshot))}"
    command = [
        "rsync",
        "--partial",
        "--checksum",
        "--timeout", str(args.io_timeout),
        "-e", ssh_transport,
        remote_arg,
        str(temporary),
    ]
    run_interruptibly(command, stop_event, args.stop_file)


def local_checkpoint_update(path, arm, config):
    if not path.exists():
        return -1
    return checkpoint_header(path, arm, config, allow_legacy_config=True)["update"]


def seed_transfer(destination, temporary):
    if destination.exists() and not temporary.exists():
        os.link(destination, temporary)


def mirror(args):
    config = asdict(ARM_CONFIGS[args.arm])
    args.root.mkdir(parents=True, exist_ok=True)
    destination = args.root / f"{args.arm}.pt"
    current_update = local_checkpoint_update(destination, args.arm, config)
    remote_root = PurePosixPath(args.remote_root)
    remote_source = remote_root / f"{args.arm}.pt"
    stop_event = threading.Event()
    old_handlers = {}

    def request_stop(signum, frame):
        stop_event.set()

    for signum in (signal.SIGINT, signal.SIGTERM):
        old_handlers[signum] = signal.signal(signum, request_stop)

    try:
        while not stopped(stop_event, args.stop_file):
            token = uuid.uuid4().hex
            remote_snapshot = remote_root / f".wide-mirror-{args.arm}.pt"
            temporary = args.root / f".{args.arm}-{token}.pt.partial"
            snapshot_created = False
            try:
                header = create_remote_snapshot(
                    args, remote_source, remote_snapshot, config, stop_event,
                )
                snapshot_created = True
                update = header["update"]
                emit("snapshot", arm=args.arm, update=update, bytes=header["size"])
                if update <= current_update:
                    emit(
                        "unchanged" if update == current_update else "remote_behind",
                        arm=args.arm,
                        local_update=current_update,
                        remote_update=update,
                    )
                else:
                    seed_transfer(destination, temporary)
                    while True:
                        try:
                            transfer_snapshot(args, remote_snapshot, temporary, stop_event)
                            checkpoint_header(
                                temporary,
                                args.arm,
                                config,
                                expected_update=update,
                                expected_size=header["size"],
                            )
                            os.replace(temporary, destination)
                            current_update = update
                            emit(
                                "published",
                                arm=args.arm,
                                update=update,
                                bytes=header["size"],
                                path=str(destination),
                            )
                            break
                        except StopRequested:
                            raise
                        except (MirrorError, OSError, subprocess.SubprocessError) as error:
                            emit("retry", arm=args.arm, update=update, error=str(error))
                            if args.once:
                                raise
                            wait_or_stop(args.retry_interval, stop_event, args.stop_file)
                if args.once:
                    return
            except StopRequested:
                raise
            except (MirrorError, OSError, subprocess.SubprocessError) as error:
                emit("retry", arm=args.arm, error=str(error))
                if args.once:
                    raise
                wait_or_stop(args.retry_interval, stop_event, args.stop_file)
                continue
            finally:
                temporary.unlink(missing_ok=True)
                if snapshot_created:
                    try:
                        cleanup_remote_snapshot(args, remote_snapshot, stop_event)
                    except (OSError, subprocess.SubprocessError) as error:
                        emit("cleanup_failed", path=str(remote_snapshot), error=str(error))
                        if args.once or stopped(stop_event, args.stop_file):
                            raise
            wait_or_stop(args.interval, stop_event, args.stop_file)
    except StopRequested:
        emit("stopped", arm=args.arm, local_update=current_update)
    finally:
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="cloud host IP or name")
    parser.add_argument("--arm", required=True, choices=tuple(ARM_CONFIGS))
    parser.add_argument("--remote-root", required=True, help="absolute cloud result directory")
    parser.add_argument("--root", required=True, type=Path, help="local mirror directory")
    parser.add_argument("--identity", type=Path, default=Path("~/.ssh/lambda_ai_ed25519"))
    parser.add_argument("--remote-python", default="/home/ubuntu/soe-job/venv/bin/python")
    parser.add_argument("--once", action="store_true", help="mirror one available checkpoint and exit")
    parser.add_argument("--interval", type=float, default=300.0)
    parser.add_argument("--retry-interval", type=float, default=15.0)
    parser.add_argument("--connect-timeout", type=int, default=10)
    parser.add_argument("--command-timeout", type=float, default=30.0)
    parser.add_argument("--io-timeout", type=int, default=30)
    parser.add_argument("--stop-file", type=Path)
    args = parser.parse_args(argv)
    args.root = args.root.expanduser().resolve()
    args.identity = args.identity.expanduser().resolve()
    if not args.identity.is_file():
        parser.error(f"SSH identity does not exist: {args.identity}")
    remote_root = PurePosixPath(args.remote_root)
    if not remote_root.is_absolute() or "\n" in args.remote_root or "\x00" in args.remote_root:
        parser.error("--remote-root must be an absolute cloud path")
    if remote_root.name != args.arm:
        parser.error("--remote-root must name the selected arm's isolated result directory")
    if any(character.isspace() for character in args.host) or args.host.startswith("-"):
        parser.error("--host must be one SSH host name or IP address")
    if args.stop_file is not None:
        args.stop_file = args.stop_file.expanduser().resolve()
    if args.interval <= 0 or args.retry_interval <= 0:
        parser.error("intervals must be positive")
    if args.connect_timeout <= 0 or args.command_timeout <= 0 or args.io_timeout <= 0:
        parser.error("timeouts must be positive")
    return args


if __name__ == "__main__":
    try:
        mirror(parse_args())
    except (MirrorError, OSError, subprocess.SubprocessError) as error:
        print(f"wide_mirror: {error}", file=sys.stderr)
        raise SystemExit(1)
