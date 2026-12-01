"""Overlap laptop evaluations with cloud work and finish locally when rentals close."""
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from scripts.wide_cloud_train import inspect_checkpoint

REPO = Path(__file__).resolve().parents[1]
BASE = REPO.parent/"wide-results"
ROOT = REPO.parent/"wide-cloud-results"


def saved(path):
    return json.loads(path.read_text())


def old_supervisor_done():
    migration = saved(ROOT/"migration.json")
    pid = migration["baseline_supervisor"]
    proc = Path(f"/proc/{pid}")
    if not proc.exists():
        return True
    command = (proc/"cmdline").read_bytes().split(b"\0")
    if b"scripts.wide_campaign" not in command:
        return True
    if str(BASE).encode() not in command:
        raise RuntimeError("The old controller PID has a different result root")
    dense = saved(BASE/"dense.json")
    child = Path("/proc")/str(migration["dense_trainer"])
    if child.exists() and b"scripts.wide_train" in (child/"cmdline").read_bytes():
        return False
    # Only retire the deliberately paused stage dispatcher. The dense child already exited.
    if not (proc/"status").read_text().split("State:")[1].lstrip().startswith("T"):
        raise RuntimeError("The baseline controller is unexpectedly runnable")
    if dense["checkpoint_update"] != 16512:
        print("Local dense stopped before the final update; remote handoff will use its checkpoint.",flush=True)
    os.kill(pid,signal.SIGKILL)
    return True


def remote_closed():
    result = subprocess.check_output([sys.executable,"-m","scripts.wide_lambda","--operational-limit","55",
          "--automatic-stop","57","--tax-cushion-percent","15","status","--json"],cwd=REPO,text=True)
    state = json.loads(result)
    return bool(state["resources"]) and all(x["lifecycle_state"] in ("stopped","launch_failed")
                                              for x in state["resources"])


def main():
    with (ROOT/"local-finish.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not old_supervisor_done():
            time.sleep(30)
        if saved(BASE/"dense.json")["checkpoint_update"] == 16512:
            cloud = ROOT/"dense/dense.pt"
            cloud.parent.mkdir(exist_ok=True)
            if not cloud.exists() and inspect_checkpoint(BASE/"dense.pt")==("dense",16512):
                try: os.link(BASE/"dense.pt",cloud)
                except FileExistsError: pass
        previous = None
        while True:
            try:
                ended = ((ROOT/"allocation-complete.json").is_file() or (ROOT/"RETURN_LOCAL").is_file()) and remote_closed()
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                print("Waiting for provider confirmation:",exc,flush=True)
                time.sleep(30)
                continue
            if ended:
                subprocess.run([sys.executable,"-u","-m","scripts.wide_sweep_local","run","--cloud-stopped",
                                  "--dense-root", str(ROOT/"dense")],cwd=REPO,check=True)
                return
            available = tuple(sorted((p.as_posix(),p.stat().st_mtime_ns)
                              for p in ROOT.glob("*/*/*.pt"))) + tuple(sorted(
                            (p.as_posix(), (p.parent/(p.parent.name+".pt")).stat().st_mtime_ns)
                            for p in ROOT.glob("*/remote-progress.json")
                            if saved(p).get("update") == 16512 and (p.parent/(p.parent.name+".pt")).is_file()))
            if available != previous:
                subprocess.run([sys.executable,"-u","-m","scripts.wide_sweep_local","evaluate-ready",
                                "--dense-root",str(ROOT/"dense")],cwd=REPO,check=True)
                previous = available
            time.sleep(30)


if __name__=="__main__":
    main()
