"""Run assigned cloud training stages, mirror recovery state, and release the owned instance."""

import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BASE = REPO.parent
MILESTONES = (2064, 8256, 16512)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def module(name, *args):
    return [sys.executable, "-u", "-m", "scripts.wide_" + name, *map(str, args)]


def run(name, *args):
    subprocess.run(module(name, *args), cwd=REPO, check=True)


def ssh(host, cmd):
    return subprocess.check_output(["ssh", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
                                   "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=10",
                                   "-i", str(Path.home()/".ssh/lambda_ai_ed25519"), "ubuntu@" + host, cmd],
                                  text=True, timeout=35)


def remote_info(host, arm):
    directory = "/home/ubuntu/soe-job/results/" + arm
    code = f"""import json, os
from pathlib import Path
r=Path({directory!r})
p=r/{(arm + '.json')!r}
pid=r/'trainer.pid'
active=False
if pid.is_file():
 try:
  info=Path('/proc')/str(int(pid.read_text().strip()))
  active=info.is_dir() and 'wide_train' in (info/'cmdline').read_bytes().decode(errors='replace')
 except (ValueError,FileNotFoundError,ProcessLookupError): pass
print(json.dumps(dict(progress=json.loads(p.read_text()) if p.is_file() else {{}},active=active)))"""
    return json.loads(ssh(host, shlex.join(["python3", "-c", code])))


def inspect_checkpoint(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    return ck["arm"], ck["update"]


def save_milestone(path, update):
    import torch
    with torch.inference_mode():
        ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        if ck["update"] != update:
            raise ValueError(f"Expected milestone {update}, got {ck['update']}")
        dest = path.parent / f"u{update:06d}" / path.name
        dest.parent.mkdir(exist_ok=True)
        if dest.exists() and inspect_checkpoint(dest) == (ck["arm"], update):
            return
        tmp = dest.with_suffix(".tmp")
        torch.save({key: ck[key] for key in ("arm", "model", "update", "config") if key in ck}, tmp)
        tmp.replace(dest)


def train_arm(args, arm):
    local = args.root / arm
    local.mkdir(parents=True, exist_ok=True)
    checkpoint = local / f"{arm}.pt"
    remote_dir = "/home/ubuntu/soe-job/results/" + arm
    mirror = ["--host", args.host, "--arm", arm, "--remote-root", remote_dir, "--root", local, "--once"]
    mirrored = inspect_checkpoint(checkpoint)[1] if checkpoint.exists() else 0
    source = None
    if arm in ("dense", "soe") and not mirrored:
        source = (args.control_dir or BASE/"wide-results") / f"{arm}.pt"
        # The legacy trainer publishes by rename. Pin the same inode throughout upload.
        os.link(source, checkpoint)
        source = checkpoint
        tag, initial_update = inspect_checkpoint(source)
        if tag != arm or initial_update < 8256:
            raise ValueError(f"Invalid continuation checkpoint: {source}")
        mirrored = initial_update
    else:
        initial_update = mirrored
    for target in MILESTONES:
        if (args.root/"RETURN_LOCAL").exists():
            return False
        if target <= initial_update:
            if target == initial_update and target < MILESTONES[-1] and arm not in ("dense", "soe"):
                save_milestone(checkpoint, target)
            continue
        state = remote_info(args.host, arm)
        progress = state["progress"]
        if not state["active"] and progress.get("update",0) < target:
            options = ["start", args.host, "--arm", arm, "--until", target,
                       "--microbatch", 4 if arm in ("dense","soe") else args.microbatch,
                       "--save-every", args.save_every]
            if source is not None:
                options += ["--resume", "--checkpoint", source]
            else:
                options += ["--resume" if (progress or mirrored) else "--fresh"]
                if mirrored and not progress:
                    options += ["--checkpoint", checkpoint]
            run("remote", *options)
            source = None
        failures = 0
        stage_started = time.monotonic()
        while True:
            try:
                info = remote_info(args.host, arm)
            except (OSError, ValueError, subprocess.SubprocessError):
                failures += 1
                if failures >= 8:
                    raise
                time.sleep(10)
                continue
            progress = info["progress"]
            returning = (args.root/"RETURN_LOCAL").exists()
            if returning and info["active"]:
                ssh(args.host, "touch " + shlex.quote(remote_dir + "/stop.requested"))
            durable = progress.get("checkpoint_update", 0)
            if progress:
                write_json(local / "remote-progress.json", progress)
            if durable > mirrored:
                try:
                    run("mirror", *mirror)
                    tag, mirrored = inspect_checkpoint(checkpoint)
                    if tag != arm:
                        raise ValueError("Mirrored arm mismatch")
                    failures = 0
                except (OSError, subprocess.SubprocessError):
                    failures += 1
                    if failures >= 5:
                        raise
                    time.sleep(8)
                    continue
            if returning and not info["active"] and progress.get("update",0) == mirrored:
                return False
            if mirrored >= target:
                if target < MILESTONES[-1] and arm not in ("dense", "soe"):
                    save_milestone(checkpoint, target)
                break
            if not info["active"] and time.monotonic() - stage_started > 90:
                raise RuntimeError(f"{arm} stopped at {progress.get('update')} before {target}; inspect trainer.log")
            time.sleep(12)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--arms", required=True, nargs="+", choices=("dense","soe","soe15","soe35","static25"))
    parser.add_argument("--microbatch", required=True, type=int)
    parser.add_argument("--save-every", type=int, default=256)
    parser.add_argument("--root", type=Path, default=BASE/"wide-cloud-results")
    parser.add_argument("--control-dir", type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    path = args.root / ("node-" + args.id + ".json")
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            for arm in args.arms:
                write_json(path, {"id":args.id, "host":args.host, "arm":arm, "status":"running", "time":time.time()})
                if not train_arm(args, arm):
                    break
            run("lambda", "--operational-limit", "55", "--automatic-stop", "57", "--tax-cushion-percent", "15", "release", "--id", args.id, "--wait-seconds", "180")
            write_json(path, {"id":args.id, "arms":args.arms, "status":"released", "time":time.time()})
        except Exception as exc:
            write_json(path, {"id":args.id, "host":args.host, "arm":arm, "status":"needs_recovery",
                              "error":str(exc), "time":time.time()})
            raise


if __name__ == "__main__":
    main()
