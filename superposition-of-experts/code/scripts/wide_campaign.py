"""Run the wide dense and SoE experiment sequentially on the local laptop GPU."""

import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


REPO = Path(__file__).resolve().parents[1]
MILESTONES = (2064, 8256, 16512)
ARMS = ("dense", "soe")


def quality_path(root, arm, milestone, split, sparse=False):
    suffix = "-sparse" if sparse else ""
    return root / f"quality-{arm}-u{milestone:06d}-{split}{suffix}.json"


def stages(root):
    yield "verify-dense-resume", "wide_train", ["--verify-cuda", "--arm", "dense"]
    for milestone in MILESTONES:
        for arm in ARMS:
            yield f"train-{arm}-{milestone}", "wide_train", ["--arm", arm, "--until", str(milestone)]
        split = "final" if milestone == MILESTONES[-1] else "dev"
        for arm in ARMS:
            yield f"{split}-{arm}-{milestone}", "wide_quality", [
                "--arm", arm, "--split", split, str(quality_path(root, arm, milestone, split)),
            ]
        yield f"compare-{split}-{milestone}", "wide_quality", [
            "--compare", *(str(quality_path(root, arm, milestone, split)) for arm in ARMS),
            str(root / f"paired-{split}-{milestone}.json"),
        ]
        yield f"routes-{milestone}", "wide_routes", ["--final" if split == "final" else "--milestone"]
    yield "speed-final", "wide_speed", []
    sparse = str(quality_path(root, "soe", MILESTONES[-1], "final", True))
    yield "qa-sparse", "wide_quality", [
        "--arm", "soe", "--split", "final", "--backend", "sparse",
        "--reference", str(quality_path(root, "soe", MILESTONES[-1], "final")), sparse,
    ]
    for arm in ARMS:
        yield f"compare-{arm}-sparse", "wide_quality", [
            "--compare", str(quality_path(root, arm, MILESTONES[-1], "final")), sparse,
            str(root / f"paired-{arm}-sparse.json"),
        ]


def gpu_adapter():
    driver = ctypes.CDLL("libcuda.so.1")
    luid = ctypes.create_string_buffer(8)
    node = ctypes.c_uint32()
    if driver.cuInit(0) or driver.cuDeviceGetLuid(luid, ctypes.byref(node), 0):
        return None
    low, high = (int.from_bytes(luid.raw[i:i + 4], "little") for i in (0, 4))
    return f"luid_0x{high:08X}_0x{low:08X}_phys_0"


def sample_gpu(adapter):
    fields = ("temperature.gpu", "power.draw", "clocks.sm", "utilization.gpu",
              "utilization.memory", "memory.used", "memory.total")
    sample = {}
    try:
        result = subprocess.check_output(["nvidia-smi", "--query-gpu=" + ",".join(fields),
                                          "--format=csv,noheader,nounits"], text=True, timeout=10)
        sample.update({key: float(value) for key, value in zip(fields, result.strip().split(","))
                       if value.strip() not in ("N/A", "[N/A]")})
        if adapter:
            command = (f"""Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory """
                       f"""-Filter "Name='{adapter}'" | Select-Object DedicatedUsage,SharedUsage | ConvertTo-Json -Compress""")
            result = subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", command],
                                             text=True, timeout=12, stderr=subprocess.DEVNULL)
            sample.update(json.loads(result))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sample["telemetry_error"] = str(exc)
    return sample


def save_state(path, state):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(state, indent=2) + "\n")
    temp.replace(path)


def campaign(root, lock_fd):
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "campaign.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"completed": {}, "started": time.time()}
    state.update(pid=os.getpid(), status="running")
    adapter = gpu_adapter()
    preflight = root / "speed-preflight.json"
    receipt = json.loads(preflight.read_text()) if preflight.exists() else {}
    if (receipt.get("status"), receipt.get("mode")) != ("complete", "preflight"):
        raise RuntimeError(f"Run the wide_speed preflight first: {preflight}")
    with (root / "campaign.log").open("a", buffering=1) as log, (root / "gpu.jsonl").open("a", buffering=1) as gpu:
        for name, module, args in stages(root):
            if name in state["completed"]:
                continue
            start = time.time()
            state.update(stage=name, stage_started=start)
            save_state(state_path, state)
            command = [sys.executable, "-u", "-m", "scripts." + module, "--root", str(root), *args]
            print(time.ctime(), " ".join(command), file=log)
            with subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                                  pass_fds=(lock_fd,)) as child:
                while True:
                    try:
                        code = child.wait(timeout=60)
                        break
                    except subprocess.TimeoutExpired:
                        gpu.write(json.dumps({"time": time.time(), "stage": name, **sample_gpu(adapter)}) + "\n")
            if code:
                state.update(status="failed", exit_code=code)
                save_state(state_path, state)
                raise subprocess.CalledProcessError(code, command)
            state["completed"][name] = {"seconds": time.time()-start, "finished": time.time()}
            state.pop("exit_code", None)
            save_state(state_path, state)
    state.update(status="complete", stage=None, finished=time.time())
    save_state(state_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign(root, lock.fileno())


if __name__ == "__main__":
    main()
