"""Benchmark one finished cloud arm, mirror its checkpoint, then release its VM."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time


REPO = Path(__file__).resolve().parents[1]
BASE = REPO.parent
KEY = Path.home() / ".ssh/lambda_ai_ed25519"
REMOTE = Path("/home/ubuntu/soe-job")
FINAL_UPDATE = 16_512
SOURCE_FILES = (
    "nanochat/__init__.py",
    "nanochat/tokenizer.py",
    "nanochat/wide_model.py",
    "nanochat/wide_decode.py",
    "nanochat/wide_kernel.py",
    "scripts/wide_quality.py",
    "scripts/wide_routes.py",
)


def ssh_base(host):
    return [
        "ssh", "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
        "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=20",
        "-i", str(KEY), "ubuntu@" + host,
    ]


def ssh(host, command, *, capture=False):
    return subprocess.run(
        [*ssh_base(host), command], check=True, text=True,
        stdout=subprocess.PIPE if capture else None,
    ).stdout if capture else None


def run_module(name, *arguments):
    subprocess.run(
        [sys.executable, "-u", "-m", "scripts." + name, *map(str, arguments)],
        cwd=REPO, check=True,
    )


def rsync(host, sources, destination):
    transport = shlex.join(ssh_base(host)[:-1])
    command = [
        "rsync", "-a", "--partial", "--checksum", "--timeout", "60",
        "-e", transport, *map(str, sources), f"ubuntu@{host}:{destination}",
    ]
    for attempt in range(6):
        result = subprocess.run(command)
        if result.returncode == 0:
            return
        if attempt == 5:
            raise subprocess.CalledProcessError(result.returncode, command)
        time.sleep(10)


def download(host, source, destination):
    transport = shlex.join(ssh_base(host)[:-1])
    command = [
        "rsync", "-a", "--partial", "--checksum", "--timeout", "60",
        "-e", transport, f"ubuntu@{host}:{source}", str(destination),
    ]
    for attempt in range(6):
        result = subprocess.run(command)
        if result.returncode == 0:
            return
        if attempt == 5:
            raise subprocess.CalledProcessError(result.returncode, command)
        time.sleep(10)


def stage(host):
    ssh(host, "mkdir -p /home/ubuntu/soe-job/eval-code/nanochat "
              "/home/ubuntu/soe-job/eval-code/scripts "
              "/home/ubuntu/soe-job/data/fineweb-followup/base/base_data "
              "/home/ubuntu/soe-job/data/fineweb-followup/base/tokenizer "
              "/home/ubuntu/soe-job/data/k2-horizon/data")
    for relative in SOURCE_FILES:
        destination = str(REMOTE / "eval-code" / Path(relative).parent) + "/"
        rsync(host, [REPO / relative], destination)
    rsync(host, [BASE / "fineweb-followup/base/tokenizer/tokenizer.pkl"],
          str(REMOTE / "data/fineweb-followup/base/tokenizer") + "/")
    rsync(host, [BASE / "fineweb-followup/base/base_data/shard_00239.parquet"],
          str(REMOTE / "data/fineweb-followup/base/base_data") + "/")
    rsync(host, sorted((BASE / "k2-horizon/data").glob("*-test.parquet")),
          str(REMOTE / "data/k2-horizon/data") + "/")
    setup = (
        "set -eu; p=~/soe-job/venv/bin/python; "
        "$p -c 'import pyarrow,tiktoken,rustbpe' 2>/dev/null || "
        "$p -m pip install --no-cache-dir pyarrow==21.0.0 tiktoken==0.11.0 rustbpe regex; "
        "$p -c 'import pyarrow,tiktoken,rustbpe; print(pyarrow.__version__,tiktoken.__version__)'"
    )
    ssh(host, setup)


def progress(host, arm):
    remote = REMOTE / "results" / arm
    code = (
        "import json; from pathlib import Path; "
        f"p=Path({str(remote / (arm + '.json'))!r}); "
        "print(json.dumps(json.loads(p.read_text()) if p.is_file() else {}))"
    )
    return json.loads(ssh(host, shlex.join(["python3", "-c", code]), capture=True))


def active(host, arm):
    command = "pgrep -af " + shlex.quote(f"scripts/wide_train.py --arm {arm}")
    result = subprocess.run([*ssh_base(host), command], text=True, stdout=subprocess.PIPE)
    return result.returncode == 0 and bool(result.stdout.strip())


def mirror(host, arm):
    run_module(
        "wide_mirror", "--host", host, "--arm", arm,
        "--remote-root", REMOTE / "results" / arm,
        "--root", BASE / "wide-cloud-results" / arm, "--once",
    )


def remote_run(host, arm, label, command):
    root = REMOTE / "results" / arm
    log = root / (label + ".log")
    full = (
        "cd ~/soe-job/eval-code && "
        + shlex.join(map(str, command))
        + " >"
        + shlex.quote(str(log))
        + " 2>&1"
    )
    ssh(host, full)


def evaluate(host, arm):
    python = str(REMOTE / "venv/bin/python")
    root = REMOTE / "results" / arm
    data = REMOTE / "data"
    quality = root / f"quality-{arm}-u016512-final.json"
    sparse = root / f"quality-{arm}-u016512-final-sparse.json"
    remote_run(host, arm, "quality-final", [
        python, "-u", "-m", "scripts.wide_quality", "--root", root,
        "--data-root", data, "--arm", arm, "--split", "final", quality,
    ])
    remote_run(host, arm, "routes-final", [
        python, "-u", "-m", "scripts.wide_routes", "--root", root,
        "--data-root", data, "--arm", arm, "--final", "--device", "cuda",
    ])
    remote_run(host, arm, "quality-sparse", [
        python, "-u", "-m", "scripts.wide_quality", "--root", root,
        "--data-root", data, "--arm", arm, "--split", "final",
        "--backend", "sparse", "--reference", quality, sparse,
    ])


def download_evaluation(host, arm):
    root = REMOTE / "results" / arm
    quality = root / f"quality-{arm}-u016512-final.json"
    sparse = root / f"quality-{arm}-u016512-final-sparse.json"
    local = BASE / "wide-cloud-results" / arm
    local.mkdir(parents=True, exist_ok=True)
    for name in (
        quality.name, sparse.name, f"routes-{arm}-u016512.json",
        "quality-final.log", "routes-final.log", "quality-sparse.log",
    ):
        download(host, root / name, local / name)
    canonicalize_evaluation_paths(arm)


def canonicalize_evaluation_paths(arm):
    """Retain remote provenance while publishing paths valid on this machine."""
    root = (BASE / "wide-cloud-results" / arm).resolve()
    data = BASE.resolve()
    quality = root / f"quality-{arm}-u016512-final.json"
    sparse = root / f"quality-{arm}-u016512-final-sparse.json"
    routes = root / f"routes-{arm}-u016512.json"
    sources = {
        "text_shard": str(
            data / "fineweb-followup/base/base_data/shard_00239.parquet"
        ),
        "tokenizer": str(data / "fineweb-followup/base/tokenizer/tokenizer.pkl"),
        "qa": {
            task: str(data / "k2-horizon/data" / f"{task}-test.parquet")
            for task in ("ARC-Challenge", "OpenBookQA", "ARC-Easy")
        },
    }
    for path in (quality, sparse):
        value = json.loads(path.read_text())
        value["remote_provenance"] = {
            key: value.get(key)
            for key in ("root", "checkpoint", "data_root", "reference", "sources")
        }
        value["root"] = str(root)
        value["checkpoint"] = str(root / f"{arm}.pt")
        value["data_root"] = str(data)
        value["sources"] = sources
        if value.get("backend") == "sparse":
            value["reference"] = str(quality)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n")
        temporary.replace(path)
    value = json.loads(routes.read_text())
    value["remote_provenance"] = {
        "checkpoint": value.get("checkpoint"),
        "data_root": value.get("data_root"),
    }
    value["checkpoint"] = str(root / f"{arm}.pt")
    value["data_root"] = str(data)
    temporary = routes.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(routes)


def validate(arm):
    root = BASE / "wide-cloud-results" / arm
    quality = json.loads((root / f"quality-{arm}-u016512-final.json").read_text())
    sparse = json.loads((root / f"quality-{arm}-sparse-u016512-final.json").read_text())
    routes = json.loads((root / f"routes-{arm}-u016512.json").read_text())
    if quality.get("status") != "complete" or quality["text"]["scored_targets"] != 49_354_172:
        raise ValueError("Final model-quality result is incomplete")
    if quality["qa"]["items"] != 4_048 or sparse.get("status") != "complete":
        raise ValueError("Final QA coverage is incomplete")
    if routes.get("update") != FINAL_UPDATE or routes.get("unique_documents") != 5_272:
        raise ValueError("Final routing result is incomplete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--arm", required=True, choices=("soe15", "soe35", "static25"))
    parser.add_argument(
        "--skip-stage",
        action="store_true",
        help="reuse code, data, and dependencies already verified on this instance",
    )
    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="wait for an already-running remote evaluation, retrieve it, and release",
    )
    args = parser.parse_args()
    if args.collect_only:
        while True:
            try:
                receipt = ssh(
                    args.host,
                    f"test -f {REMOTE}/results/{args.arm}/eval.complete && echo COMPLETE",
                    capture=True,
                )
                if receipt.strip() == "COMPLETE":
                    break
            except (OSError, subprocess.SubprocessError):
                pass
            time.sleep(15)
        mirror(args.host, args.arm)
        download_evaluation(args.host, args.arm)
        validate(args.arm)
        run_module("lambda", "release", "--id", args.id, "--wait-seconds", "180")
        return
    if not args.skip_stage:
        stage(args.host)
    last_mirror = 0
    while True:
        state = progress(args.host, args.arm)
        durable = state.get("checkpoint_update", 0)
        if durable > last_mirror:
            mirror(args.host, args.arm)
            last_mirror = durable
        if durable == FINAL_UPDATE and not active(args.host, args.arm):
            break
        time.sleep(20)
    evaluate(args.host, args.arm)
    mirror(args.host, args.arm)
    download_evaluation(args.host, args.arm)
    validate(args.arm)
    run_module("lambda", "release", "--id", args.id, "--wait-seconds", "180")


if __name__ == "__main__":
    main()
