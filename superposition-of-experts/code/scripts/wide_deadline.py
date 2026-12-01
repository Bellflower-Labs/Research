"""Arm a Lambda VM with a root-owned emergency termination deadline.

The local ledger watchdog remains the primary budget control. This file adds an
independent deadline inside the rented VM for the case where the laptop is
offline. Run ``arm`` again after ``wide_lambda.py extend`` changes the approved
ledger deadline. A generation marker makes re-arming fail safe: the new timer
is running before it becomes active, and an old timer becomes a no-op only
after the marker switches.

The API token exists on the VM only under a mode-0700 directory in ``/run`` as
a mode-0400 root-owned file. It crosses SSH through anonymous stdin. It never
appears in an SSH argument, systemd unit, environment variable, cloud-init
metadata, or persistent filesystem.

The deadline survives SSH logout because it is a system service. It does not
survive a VM reboot because every installed file is under ``/run``. A provider
control-plane outage can delay termination. A network outage is retried while
the VM and its systemd service remain alive. Provider failure that stops the VM
or systemd prevents the in-VM deadline from running.
"""

import argparse
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING
import fcntl
import ipaddress
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import stat
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener


API_BASE = "https://cloud.lambda.com/api/v1"
TERMINATE_URL = API_BASE + "/instance-operations/terminate"
DEFAULT_LEDGER = Path("~/.local/state/soe-rental/wide-lambda.json")
DEFAULT_API_TOKEN = Path("~/.config/soe-rental/api-key")
RUN_DIR = Path("/run/wide-deadline")
STATE_PATH = RUN_DIR / "active.json"
MIN_ARM_LEAD_SECONDS = 30
RETRY_SECONDS = 20
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
GENERATION = re.compile(r"[a-f0-9]{24}\Z")


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        raise HTTPError(request.full_url, code, "redirect refused", headers, fp)


class APIRequestError(RuntimeError):
    def __init__(self, status_code=None):
        self.status_code = status_code
        detail = f"HTTP {status_code}" if status_code is not None else "transport failure"
        super().__init__(f"Lambda API request failed: {detail}")


def parse_deadline(text):
    candidate = text.strip()
    if candidate.endswith("Z"):
        candidate = candidate[:-1] + "+00:00"
    try:
        value = datetime.fromisoformat(candidate)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 deadline: {text!r}") from exc
    if value.tzinfo is None:
        raise ValueError("Deadline must include Z or an explicit UTC offset")
    return value.astimezone(timezone.utc).replace(microsecond=0)


def deadline_from_minutes(text, now=None):
    try:
        minutes = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid minute count: {text!r}") from exc
    if not minutes.is_finite() or minutes <= 0:
        raise ValueError("Minutes must be a finite positive number")
    seconds = int((minutes * 60).to_integral_value(rounding=ROUND_CEILING))
    base = now or datetime.now(timezone.utc)
    return (base + timedelta(seconds=seconds)).replace(microsecond=0)


def iso_utc(value):
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def calendar_utc(value):
    return value.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def validate_identifier(value, label):
    if not IDENTIFIER.fullmatch(value):
        raise ValueError(f"Invalid {label}: {value!r}")
    return value


def normalize_ip(value):
    try:
        return str(ipaddress.ip_address(value))
    except ValueError as exc:
        raise ValueError(f"SSH host must be a numeric instance IP: {value!r}") from exc


def read_token(path):
    raw = path.read_bytes()
    token = raw.strip()
    if not token or b"\n" in token or b"\r" in token:
        raise ValueError("API token file must contain one non-empty token")
    try:
        decoded = token.decode("ascii")
    except UnicodeDecodeError:
        raise ValueError("API token file contains non-ASCII bytes") from None
    if any(character < "!" or character > "~" for character in decoded):
        raise ValueError("API token file contains invalid characters")
    return token


def api_request(url, token, method="GET", payload=None, timeout=20):
    try:
        decoded_token = token.decode("ascii")
    except UnicodeDecodeError:
        raise APIRequestError() from None
    headers = {
        "Accept": "application/json",
        "Authorization": "Bearer " + decoded_token,
        "User-Agent": "WideResearch/1.0",
    }
    data = None
    if payload is not None:
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers["Content-Type"] = "application/json"
    try:
        request = Request(url, data=data, method=method, headers=headers)
        with build_opener(NoRedirects()).open(request, timeout=timeout) as response:
            if response.geturl() != url:
                raise APIRequestError()
            body = response.read()
            return response.status, json.loads(body) if body else None
    except APIRequestError:
        raise
    except HTTPError as exc:
        raise APIRequestError(exc.code) from None
    except Exception:
        raise APIRequestError() from None


def validate_with_api(instance_id, host, token):
    url = API_BASE + "/instances/" + quote(instance_id, safe="")
    status_code, response = api_request(url, token)
    if status_code != 200 or not isinstance(response, dict):
        raise RuntimeError(f"Lambda instance lookup failed with HTTP {status_code}")
    instance = response.get("data")
    if not isinstance(instance, dict):
        raise RuntimeError("Lambda instance lookup returned no data object")
    if instance.get("id") != instance_id:
        raise RuntimeError("Lambda instance lookup returned a different instance ID")
    if normalize_ip(str(instance.get("ip", ""))) != host:
        raise RuntimeError("Lambda instance lookup IP does not match the pinned SSH host")
    return {
        "source": "lambda_api",
        "provider_status": instance.get("status"),
        "ledger_deadline": None,
        "resource_label": None,
    }


def _ledger_resource(ledger, instance_id, host, resource_label):
    if ledger.get("schema_version") != 1 or ledger.get("provider") != "lambda":
        raise RuntimeError("Ledger is not Lambda schema version 1")
    resources = ledger.get("resources")
    if not isinstance(resources, dict):
        raise RuntimeError("Ledger resources field is not an object")
    if resource_label is not None:
        candidates = [(resource_label, resources.get(resource_label))]
    else:
        candidates = list(resources.items())
    matches = []
    for label, resource in candidates:
        if not isinstance(resource, dict) or resource.get("provider") != "lambda":
            continue
        instances = resource.get("instances")
        if not isinstance(instances, dict):
            continue
        instance = instances.get(instance_id)
        if not isinstance(instance, dict):
            continue
        if instance.get("id") == instance_id and normalize_ip(str(instance.get("ip", ""))) == host:
            matches.append((label, resource, instance))
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one ledger-owned entry for {instance_id} at {host}, found {len(matches)}"
        )
    return matches[0]


def validate_with_ledger(path, instance_id, host, resource_label):
    ledger_path = path.expanduser().resolve()
    lock_path = Path(str(ledger_path) + ".lock")
    with lock_path.open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        ledger = json.loads(ledger_path.read_text())
    label, resource, instance = _ledger_resource(ledger, instance_id, host, resource_label)
    if resource.get("lifecycle_state") != "active":
        raise RuntimeError(
            f"Ledger resource {label!r} is {resource.get('lifecycle_state')!r}, not active"
        )
    if instance.get("ownership_source") not in {"launch_response", "exact_label_reconciliation"}:
        raise RuntimeError("Ledger entry lacks an accepted ownership source")
    ledger_deadline = parse_deadline(str(resource.get("deadline_at", "")))
    return {
        "source": "ledger",
        "provider_status": instance.get("provider_status"),
        "ledger_deadline": ledger_deadline,
        "resource_label": label,
    }


def service_unit(generation, instance_id):
    worker = RUN_DIR / f"worker-{generation}.py"
    token = RUN_DIR / f"token-{generation}"
    return f"""[Unit]
Description=Terminate Lambda instance {instance_id} at its emergency deadline

[Service]
Type=exec
User=root
UMask=0077
WorkingDirectory={RUN_DIR}
ExecStart=/usr/bin/python3 {worker} remote-worker --generation {generation} --instance-id {instance_id} --token-path {token} --state-path {STATE_PATH}
Restart=on-failure
RestartSec=10s
NoNewPrivileges=true
PrivateTmp=true
ProtectHome=true
ProtectSystem=strict
StandardOutput=null
StandardError=journal
"""


def timer_unit(generation, instance_id, deadline):
    return f"""[Unit]
Description=Emergency deadline for Lambda instance {instance_id}

[Timer]
OnCalendar={calendar_utc(deadline)}
AccuracySec=1s
RandomizedDelaySec=0
Unit=wide-deadline-{generation}.service

[Install]
WantedBy=timers.target
"""


def _write_file(path, data, mode):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags, mode)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(descriptor)
    os.chmod(path, mode)


def _atomic_json(path, payload, mode=0o600):
    temporary = path.with_name(path.name + ".new")
    try:
        temporary.unlink(missing_ok=True)
        _write_file(temporary, (json.dumps(payload, separators=(",", ":")) + "\n").encode(), mode)
        os.replace(temporary, path)
        descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        temporary.unlink(missing_ok=True)


def _run(command, check=True):
    return subprocess.run(command, check=check, text=True, capture_output=True)


def _secure_root_file(path, expected_mode):
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    descriptor = os.open(path, flags)
    try:
        details = os.fstat(descriptor)
        if not stat.S_ISREG(details.st_mode) or details.st_uid != 0:
            raise PermissionError(f"{path} must be a root-owned regular file")
        if stat.S_IMODE(details.st_mode) != expected_mode:
            raise PermissionError(f"{path} must have mode {expected_mode:o}")
        with os.fdopen(descriptor, "rb", closefd=False) as stream:
            return stream.read()
    finally:
        os.close(descriptor)


def _safe_run_dir():
    if not _run_mount_is_tmpfs():
        raise RuntimeError("/run is not a distinct tmpfs mount; refusing to store the API token")
    RUN_DIR.mkdir(mode=0o700, exist_ok=True)
    details = RUN_DIR.stat()
    if not stat.S_ISDIR(details.st_mode) or details.st_uid != 0:
        raise PermissionError(f"{RUN_DIR} must be a root-owned directory")
    os.chmod(RUN_DIR, 0o700)


def _run_mount_is_tmpfs():
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        before, separator, after = line.partition(" - ")
        fields = before.split()
        if separator and len(fields) > 4 and fields[4] == "/run":
            return after.split()[0] == "tmpfs"
    return False


def _unit_paths(generation):
    base = Path("/run/systemd/system")
    return (
        base / f"wide-deadline-{generation}.service",
        base / f"wide-deadline-{generation}.timer",
    )


def _install_units(generation, instance_id, deadline):
    service_path, timer_path = _unit_paths(generation)
    _write_file(service_path, service_unit(generation, instance_id).encode(), 0o600)
    try:
        _write_file(timer_path, timer_unit(generation, instance_id, deadline).encode(), 0o600)
    except BaseException:
        service_path.unlink(missing_ok=True)
        raise
    return service_path, timer_path


def _remove_generation(generation):
    if not generation or not GENERATION.fullmatch(generation):
        return
    timer_name = f"wide-deadline-{generation}.timer"
    _run(["/usr/bin/systemctl", "stop", timer_name], check=False)
    for path in (*_unit_paths(generation), RUN_DIR / f"worker-{generation}.py", RUN_DIR / f"token-{generation}"):
        path.unlink(missing_ok=True)


def remote_install_staged(metadata_path, staged_token_path):
    if os.geteuid() != 0:
        raise PermissionError("Remote installation must run as root")
    metadata = json.loads(_secure_root_file(metadata_path, 0o600))
    generation = metadata["generation"]
    instance_id = validate_identifier(metadata["instance_id"], "instance ID")
    validate_identifier(generation, "generation")
    if not GENERATION.fullmatch(generation):
        raise ValueError("Invalid generation")
    validated_ip = normalize_ip(metadata["validated_ip"])
    deadline = parse_deadline(metadata["deadline"])
    if deadline.timestamp() - time.time() < MIN_ARM_LEAD_SECONDS:
        raise RuntimeError(
            f"Deadline must be at least {MIN_ARM_LEAD_SECONDS} seconds after remote installation"
        )
    staged_source_path = Path(metadata["staged_source"])
    source = _secure_root_file(staged_source_path, 0o500)
    token = _secure_root_file(staged_token_path, 0o400)
    if not token:
        raise ValueError("Staged API token is empty")
    _safe_run_dir()
    prior = None
    if STATE_PATH.exists():
        prior = json.loads(_secure_root_file(STATE_PATH, 0o600))
    worker_path = RUN_DIR / f"worker-{generation}.py"
    token_path = RUN_DIR / f"token-{generation}"
    _write_file(worker_path, source, 0o500)
    try:
        _write_file(token_path, token, 0o400)
        service_path, timer_path = _install_units(generation, instance_id, deadline)
    except BaseException:
        worker_path.unlink(missing_ok=True)
        token_path.unlink(missing_ok=True)
        raise
    timer_name = f"wide-deadline-{generation}.timer"
    try:
        _run(["/usr/bin/systemctl", "daemon-reload"])
        _run(["/usr/bin/systemctl", "start", timer_name])
        active = _run(
            ["/usr/bin/systemctl", "show", timer_name, "--property=ActiveState", "--value"]
        ).stdout.strip()
        next_elapse = _run(
            [
                "/usr/bin/systemctl",
                "--timestamp=utc",
                "show",
                timer_name,
                "--property=NextElapseUSecRealtime",
                "--value",
            ]
        ).stdout.strip()
        expected_elapse = calendar_utc(deadline)
        if (
            active != "active"
            or not next_elapse
            or next_elapse == "n/a"
            or expected_elapse not in next_elapse
        ):
            raise RuntimeError(
                f"Staged timer verification failed: active={active!r}, next={next_elapse!r}"
            )
        state = {
            "schema_version": 1,
            "generation": generation,
            "instance_id": instance_id,
            "validated_ip": validated_ip,
            "deadline": iso_utc(deadline),
            "timer": timer_name,
            "armed_at": iso_utc(datetime.now(timezone.utc)),
        }
        _atomic_json(STATE_PATH, state)
    except BaseException:
        _run(["/usr/bin/systemctl", "stop", timer_name], check=False)
        service_path.unlink(missing_ok=True)
        timer_path.unlink(missing_ok=True)
        worker_path.unlink(missing_ok=True)
        token_path.unlink(missing_ok=True)
        _run(["/usr/bin/systemctl", "daemon-reload"], check=False)
        raise
    prior_generation = prior.get("generation") if isinstance(prior, dict) else None
    if prior_generation != generation:
        _remove_generation(prior_generation)
        _run(["/usr/bin/systemctl", "daemon-reload"], check=False)
    print(json.dumps({
        "status": "armed",
        "generation": generation,
        "instance_id": instance_id,
        "validated_ip": validated_ip,
        "deadline": iso_utc(deadline),
        "timer_active": active,
        "next_elapse": next_elapse,
    }, sort_keys=True))


def remote_install_entry(metadata_path, staged_token_path):
    stage_dir = metadata_path.parent
    try:
        remote_install_staged(metadata_path, staged_token_path)
    finally:
        if stage_dir.name.startswith("wide-deadline-stage-") and stage_dir.parent == Path("/run"):
            for child in stage_dir.iterdir() if stage_dir.exists() else ():
                child.unlink(missing_ok=True)
            try:
                stage_dir.rmdir()
            except FileNotFoundError:
                pass


def _active_generation(state_path, generation, instance_id):
    try:
        state = json.loads(_secure_root_file(state_path, 0o600))
    except (FileNotFoundError, json.JSONDecodeError, PermissionError):
        return False
    return state.get("generation") == generation and state.get("instance_id") == instance_id


def remote_worker(generation, instance_id, token_path, state_path):
    if os.geteuid() != 0:
        raise PermissionError("Deadline worker must run as root")
    validate_identifier(instance_id, "instance ID")
    if not GENERATION.fullmatch(generation):
        raise ValueError("Invalid generation")
    token = _secure_root_file(token_path, 0o400)
    last_result = None
    while _active_generation(state_path, generation, instance_id):
        try:
            status_code, _ = api_request(
                TERMINATE_URL,
                token,
                method="POST",
                payload={"instance_ids": [instance_id]},
                timeout=15,
            )
            result = f"HTTP {status_code}"
        except APIRequestError as exc:
            result = f"HTTP {exc.status_code}" if exc.status_code is not None else "transport failure"
        except Exception as exc:
            result = type(exc).__name__
        if result != last_result:
            print(f"wide-deadline termination request result: {result}", file=sys.stderr, flush=True)
            last_result = result
        time.sleep(RETRY_SECONDS)


REMOTE_BOOTSTRAP = r'''import json, os, pathlib, re, subprocess, sys
def read_exact(size):
    chunks = []
    remaining = size
    while remaining:
        chunk = sys.stdin.buffer.read(remaining)
        if not chunk:
            raise EOFError("incomplete deadline payload")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)
header = json.loads(sys.stdin.buffer.readline())
generation = header["generation"]
if not re.fullmatch(r"[a-f0-9]{24}", generation):
    raise ValueError("invalid generation")
run_mount = False
for line in pathlib.Path("/proc/self/mountinfo").read_text().splitlines():
    before, separator, after = line.partition(" - ")
    fields = before.split()
    if separator and len(fields) > 4 and fields[4] == "/run":
        run_mount = after.split()[0] == "tmpfs"
        break
if not run_mount:
    raise RuntimeError("/run is not a distinct tmpfs mount")
stage = pathlib.Path("/run") / ("wide-deadline-stage-" + generation)
os.mkdir(stage, 0o700)
def save(name, size, mode):
    path = stage / name
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        data = read_exact(size)
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    finally:
        os.close(fd)
    os.chmod(path, mode)
    return path
try:
    source = save("wide_deadline.py", header["source_size"], 0o500)
    token = save("token", header["token_size"], 0o400)
    metadata = save("metadata.json", header["metadata_size"], 0o600)
except BaseException:
    for child in stage.iterdir():
        child.unlink()
    stage.rmdir()
    raise
os.execv("/usr/bin/systemd-run", [
    "systemd-run", "--quiet", "--wait", "--pipe", "--collect",
    "--unit=wide-deadline-install-" + generation,
    "--property=UMask=0077", "--property=User=root",
    "/usr/bin/python3", str(source), "remote-install-staged",
    "--metadata", str(metadata), "--token", str(token),
])
'''


REMOTE_VERIFY = r'''import json, os, pathlib, stat, subprocess
run = pathlib.Path("/run/wide-deadline")
state_path = run / "active.json"
details = run.stat()
if details.st_uid != 0 or stat.S_IMODE(details.st_mode) != 0o700:
    raise PermissionError("deadline directory permissions are invalid")
state_details = state_path.stat()
if state_details.st_uid != 0 or stat.S_IMODE(state_details.st_mode) != 0o600:
    raise PermissionError("deadline state permissions are invalid")
state = json.loads(state_path.read_text())
generation = state["generation"]
token = run / ("token-" + generation)
token_details = token.stat()
if token_details.st_uid != 0 or stat.S_IMODE(token_details.st_mode) != 0o400:
    raise PermissionError("deadline token permissions are invalid")
timer = state["timer"]
def show(prop):
    return subprocess.check_output(
        [
            "/usr/bin/systemctl", "--timestamp=utc", "show", timer,
            "--property=" + prop, "--value",
        ],
        text=True,
    ).strip()
print(json.dumps({
    "state": state,
    "active_state": show("ActiveState"),
    "next_elapse": show("NextElapseUSecRealtime"),
    "run_dir_mode": "0700",
    "token_mode": "0400",
}, sort_keys=True))
'''


def ssh_command(args, remote_program):
    key = args.ssh_key.expanduser().resolve()
    known_hosts = args.known_hosts.expanduser().resolve()
    if not key.is_file():
        raise FileNotFoundError(f"SSH key does not exist: {key}")
    if not known_hosts.is_file():
        raise FileNotFoundError(f"Pinned known-hosts file does not exist: {known_hosts}")
    validate_identifier(args.ssh_user, "SSH user")
    host = normalize_ip(args.host)
    remote = "sudo -n /usr/bin/python3 -c " + shlex.quote(remote_program)
    return [
        "ssh",
        "-T",
        "-o", "BatchMode=yes",
        "-o", "IdentitiesOnly=yes",
        "-o", "StrictHostKeyChecking=yes",
        "-o", "UpdateHostKeys=no",
        "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=5",
        "-o", "ServerAliveCountMax=3",
        "-o", f"UserKnownHostsFile={known_hosts}",
        "-o", "GlobalKnownHostsFile=/dev/null",
        "-i", str(key),
        "-l", args.ssh_user,
        "--", host,
        remote,
    ]


def _decode_receipt(stdout):
    for line in reversed(stdout.splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise RuntimeError("Remote command returned no JSON receipt")


def arm(args):
    instance_id = validate_identifier(args.instance_id, "instance ID")
    host = normalize_ip(args.host)
    now = datetime.now(timezone.utc)
    deadline = parse_deadline(args.deadline) if args.deadline else deadline_from_minutes(args.minutes, now)
    if args.dry_run:
        generation = "0" * 24
        print(json.dumps({
            "status": "dry-run",
            "instance_id": instance_id,
            "validated_ip": host,
            "deadline": iso_utc(deadline),
            "service_unit": service_unit(generation, instance_id),
            "timer_unit": timer_unit(generation, instance_id, deadline),
            "network_contacted": False,
            "credentials_read": False,
        }, indent=2, sort_keys=True))
        return
    token_path = args.api_token_file.expanduser().resolve()
    if args.validation == "ledger":
        validation = validate_with_ledger(
            args.ledger, instance_id, host, args.resource_label
        )
        if deadline > validation["ledger_deadline"]:
            raise RuntimeError(
                "Requested VM deadline exceeds the ledger deadline. Run wide_lambda.py extend first"
            )
        token = read_token(token_path)
    else:
        token = read_token(token_path)
        validation = validate_with_api(instance_id, host, token)
    if deadline.timestamp() - time.time() < MIN_ARM_LEAD_SECONDS:
        raise RuntimeError(f"Deadline must be at least {MIN_ARM_LEAD_SECONDS} seconds in the future")
    generation = secrets.token_hex(12)
    source = Path(__file__).resolve().read_bytes()
    metadata = json.dumps({
        "generation": generation,
        "instance_id": instance_id,
        "validated_ip": host,
        "deadline": iso_utc(deadline),
        "validation_source": validation["source"],
        "resource_label": validation["resource_label"],
        "staged_source": f"/run/wide-deadline-stage-{generation}/wide_deadline.py",
    }, separators=(",", ":")).encode()
    header = json.dumps({
        "generation": generation,
        "source_size": len(source),
        "token_size": len(token),
        "metadata_size": len(metadata),
    }, separators=(",", ":")).encode() + b"\n"
    result = subprocess.run(
        ssh_command(args, REMOTE_BOOTSTRAP),
        input=header + source + token + metadata,
        capture_output=True,
    )
    if result.returncode:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Remote deadline installation failed: {stderr}")
    receipt = _decode_receipt(result.stdout.decode("utf-8", errors="replace"))
    if receipt.get("status") != "armed" or receipt.get("generation") != generation:
        raise RuntimeError(f"Remote deadline receipt is invalid: {receipt}")
    receipt["validation_source"] = validation["source"]
    receipt["resource_label"] = validation["resource_label"]
    print(json.dumps(receipt, indent=2, sort_keys=True))


def verify(args):
    instance_id = validate_identifier(args.instance_id, "instance ID")
    result = subprocess.run(ssh_command(args, REMOTE_VERIFY), capture_output=True)
    if result.returncode:
        stderr = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Remote deadline verification failed: {stderr}")
    receipt = _decode_receipt(result.stdout.decode("utf-8", errors="replace"))
    state = receipt.get("state", {})
    if state.get("instance_id") != instance_id:
        raise RuntimeError("Remote deadline is armed for a different instance ID")
    if normalize_ip(str(state.get("validated_ip", ""))) != normalize_ip(args.host):
        raise RuntimeError("Remote deadline is armed for a different instance IP")
    if receipt.get("active_state") != "active" or not receipt.get("next_elapse"):
        raise RuntimeError(f"Remote timer is not active: {receipt}")
    expected_elapse = calendar_utc(parse_deadline(str(state.get("deadline", ""))))
    if expected_elapse not in receipt["next_elapse"]:
        raise RuntimeError("Remote timer next trigger does not match its active deadline")
    print(json.dumps(receipt, indent=2, sort_keys=True))


def smoke_test():
    fixed = datetime(2030, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    calculated = deadline_from_minutes("2.5", fixed)
    if calculated != datetime(2030, 1, 2, 3, 6, 35, tzinfo=timezone.utc):
        raise AssertionError("Relative deadline clock calculation failed")
    parsed = parse_deadline("2030-01-02T04:06:35+01:00")
    if parsed != calculated:
        raise AssertionError("Absolute deadline UTC conversion failed")
    generation = "1" * 24
    unit = timer_unit(generation, "instance-123", parsed)
    if "OnCalendar=2030-01-02 03:06:35 UTC" not in unit:
        raise AssertionError("Timer does not contain the expected UTC deadline")
    if "Authorization" in service_unit(generation, "instance-123"):
        raise AssertionError("Service unit contains authentication material")
    with tempfile.TemporaryDirectory() as temporary:
        state_path = Path(temporary) / "active.json"
        state_path.write_text(json.dumps({
            "generation": generation,
            "instance_id": "instance-123",
        }))
        os.chmod(state_path, 0o600)
        if os.geteuid() == 0:
            if not _active_generation(state_path, generation, "instance-123"):
                raise AssertionError("Active generation check failed")
            if _active_generation(state_path, "2" * 24, "instance-123"):
                raise AssertionError("Inactive generation check failed")
    print(json.dumps({
        "smoke_test": "passed",
        "absolute_deadline": iso_utc(parsed),
        "relative_deadline": iso_utc(calculated),
        "network_contacted": False,
        "credentials_read": False,
    }, sort_keys=True))


def add_ssh_arguments(parser):
    parser.add_argument("--host", required=True, help="Exact numeric IP of the Lambda instance")
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--ssh-key", type=Path, required=True)
    parser.add_argument("--known-hosts", type=Path, required=True)
    parser.add_argument("--ssh-user", default="ubuntu")


def build_parser():
    epilog = """Lifecycle: launch with wide_lambda.py, arm this deadline, and keep the
local wide_lambda.py watchdog running as the primary control. For an extension,
run wide_lambda.py extend first, then run this arm command again with the new
deadline, and verify it. Re-arming stages and starts the replacement before an
atomic generation switch. The old generation cannot terminate after the switch.
The in-VM deadline is lost on reboot and cannot act during provider or VM failure.
"""
    parser = argparse.ArgumentParser(description=__doc__, epilog=epilog)
    commands = parser.add_subparsers(dest="command", required=True)
    arm_parser = commands.add_parser("arm", help="Install or replace the in-VM deadline")
    add_ssh_arguments(arm_parser)
    deadline = arm_parser.add_mutually_exclusive_group(required=True)
    deadline.add_argument("--deadline", help="Absolute ISO-8601 deadline with timezone")
    deadline.add_argument("--minutes", help="Minutes from the local current UTC time")
    arm_parser.add_argument("--api-token-file", type=Path, default=DEFAULT_API_TOKEN)
    arm_parser.add_argument("--validation", choices=("ledger", "api"), default="ledger")
    arm_parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    arm_parser.add_argument("--resource-label")
    arm_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Render units without reading credentials or contacting API or SSH",
    )
    arm_parser.set_defaults(handler=arm)
    verify_parser = commands.add_parser("verify", help="Verify the armed root system timer")
    add_ssh_arguments(verify_parser)
    verify_parser.set_defaults(handler=verify)
    worker_parser = commands.add_parser("remote-worker", help=argparse.SUPPRESS)
    worker_parser.add_argument("--generation", required=True)
    worker_parser.add_argument("--instance-id", required=True)
    worker_parser.add_argument("--token-path", type=Path, required=True)
    worker_parser.add_argument("--state-path", type=Path, required=True)
    worker_parser.set_defaults(
        handler=lambda args: remote_worker(
            args.generation, args.instance_id, args.token_path, args.state_path
        )
    )
    install_parser = commands.add_parser("remote-install-staged", help=argparse.SUPPRESS)
    install_parser.add_argument("--metadata", type=Path, required=True)
    install_parser.add_argument("--token", type=Path, required=True)
    install_parser.set_defaults(
        handler=lambda args: remote_install_entry(args.metadata, args.token)
    )
    smoke_parser = commands.add_parser("smoke-test", help="Run clock and unit checks offline")
    smoke_parser.set_defaults(handler=lambda args: smoke_test())
    return parser


def main():
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
