"""Run Lambda Cloud instances under a durable local spending ledger."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING
import fcntl
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Callable, Iterator
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener
import uuid


API_ROOT = "https://cloud.lambda.com/api/v1"
API_KEY_PATH = Path("~/.config/soe-rental/api-key").expanduser()
DEFAULT_LEDGER = Path("~/.local/state/soe-rental/wide-lambda.json").expanduser()
MANAGED_BY = "soe-wide-lambda"
SCHEMA_VERSION = 1
MAX_HARD_CAP_CENTS = 6_000
TERMINAL_STATES = {"launch_failed", "stopped"}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def stamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds")


def parse_stamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def dollars(cents: Decimal) -> float:
    return float((cents / 100).quantize(Decimal("0.01"), rounding=ROUND_CEILING))


def job_slug(value: str) -> str:
    result = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    if not result:
        raise ValueError("job must contain a letter or digit")
    return result[:20]


class LambdaAPIError(RuntimeError):
    def __init__(self, message: str, http_status: int | None = None):
        super().__init__(message)
        self.http_status = http_status

    @property
    def definitive_rejection(self) -> bool:
        return self.http_status is not None and 400 <= self.http_status < 500 and self.http_status != 408


class BudgetError(RuntimeError):
    pass


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LambdaAPI:
    def __init__(self, token: str, timeout: float = 25):
        if not token:
            raise ValueError("Lambda API key is empty")
        self.token = token
        self.timeout = timeout
        self.opener = build_opener(NoRedirects())

    def _redact(self, value):
        return str(value).replace(self.token, "[redacted]")

    def request(self, endpoint: str, method: str = "GET", data: dict | None = None) -> Any:
        request = Request(
            API_ROOT + endpoint,
            method=method,
            data=None if data is None else json.dumps(data).encode(),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/json",
                "Content-Type": "application/json",
                "User-Agent": "WideResearch/1.0",
            },
        )
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                envelope = json.load(response)
        except HTTPError as exc:
            try:
                error = json.loads(exc.read().decode()).get("error", {})
                detail = self._redact(error.get("code") or error.get("message") or exc.reason)
            except (UnicodeDecodeError, json.JSONDecodeError):
                detail = self._redact(exc.reason)
            raise LambdaAPIError(
                f"Lambda {method} {endpoint} returned HTTP {exc.code}: {detail}", exc.code
            ) from None
        except (URLError, TimeoutError, OSError) as exc:
            raise LambdaAPIError(
                f"Lambda {method} {endpoint} did not return a response: {self._redact(exc)}"
            ) from None
        if not isinstance(envelope, dict) or "data" not in envelope:
            raise LambdaAPIError(f"Lambda {method} {endpoint} returned an invalid success envelope")
        return envelope["data"]

    def instance_types(self):
        return self.request("/instance-types")

    def instances(self):
        return self.request("/instances")

    def launch(self, data):
        return self.request("/instance-operations/launch", "POST", data)

    def terminate(self, ids):
        return self.request("/instance-operations/terminate", "POST", {"instance_ids": ids})


class LedgerTransaction:
    def __init__(self, path: Path, data: dict[str, Any]):
        self.path, self.data = path, data

    def save(self) -> None:
        encoded = (json.dumps(self.data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
        descriptor, name = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".tmp", dir=self.path.parent)
        temporary = Path(name)
        try:
            os.fchmod(descriptor, 0o600)
            with os.fdopen(descriptor, "wb") as file:
                file.write(encoded)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.path)
            directory = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if temporary.exists():
                temporary.unlink()


class LedgerStore:
    def __init__(self, path: Path):
        self.path = path
        self.lock_path = path.with_name(path.name + ".lock")

    @contextmanager
    def locked(self) -> Iterator[LedgerTransaction]:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.lock_path.open("a+b") as lock:
            os.chmod(self.lock_path, 0o600)
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            data = json.loads(self.path.read_text()) if self.path.exists() else {}
            try:
                yield LedgerTransaction(self.path, data)
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


class Supervisor:
    def __init__(
        self,
        store: LedgerStore,
        api: Any,
        clock: Callable[[], datetime] = utc_now,
        sleeper: Callable[[float], None] = time.sleep,
        launch_interval: float = 12.1,
        operational_cents: int | None = None,
        stop_cents: int | None = None,
        hard_cap_cents: int | None = None,
        tax_bps: int | None = None,
    ):
        supplied = any(value is not None for value in (operational_cents, stop_cents, hard_cap_cents, tax_bps))
        operational_cents = 4_800 if operational_cents is None else operational_cents
        stop_cents = 5_000 if stop_cents is None else stop_cents
        hard_cap_cents = 6_000 if hard_cap_cents is None else hard_cap_cents
        tax_bps = 1_000 if tax_bps is None else tax_bps
        if not (0 < operational_cents <= stop_cents < hard_cap_cents <= MAX_HARD_CAP_CENTS):
            raise ValueError("limits must satisfy 0 < operational <= automatic stop < hard cap <= $60")
        if tax_bps < 0:
            raise ValueError("tax cushion cannot be negative")
        self.store, self.api = store, api
        self.clock, self.sleeper, self.launch_interval = clock, sleeper, launch_interval
        configured = {
            "operational_cents_including_tax": operational_cents,
            "automatic_stop_cents_including_tax": stop_cents,
            "hard_cap_cents_including_tax": hard_cap_cents,
            "tax_cushion_basis_points": tax_bps,
        }
        self.settings = configured if supplied else None

    def _ledger(self, tx: LedgerTransaction) -> dict[str, Any]:
        if not tx.data:
            settings = self.settings or {
                "operational_cents_including_tax": 4_800,
                "automatic_stop_cents_including_tax": 5_000,
                "hard_cap_cents_including_tax": 6_000,
                "tax_cushion_basis_points": 1_000,
            }
            tx.data.update(
                {
                    "schema_version": SCHEMA_VERSION,
                    "provider": "lambda",
                    "owner_token": uuid.uuid4().hex,
                    "created_at": stamp(self.clock()),
                    "budget": settings.copy(),
                    "jobs": {},
                    "resources": {},
                }
            )
            tx.save()
        ledger = tx.data
        if ledger.get("schema_version") != SCHEMA_VERSION or ledger.get("provider") != "lambda":
            raise ValueError("unsupported wide Lambda ledger")
        if self.settings is not None and ledger.get("budget") != self.settings:
            raise ValueError("budget options do not match the initialized ledger")
        self.settings = ledger["budget"].copy()
        return ledger

    def _multiplier(self, ledger):
        return Decimal(10_000 + ledger["budget"]["tax_cushion_basis_points"]) / Decimal(10_000)

    @staticmethod
    def _units(resource):
        if resource["instances"]:
            return list(resource["instances"].values())
        return [None] if resource["lifecycle_state"] not in TERMINAL_STATES else []

    def _costs(self, ledger, resource, now):
        hourly, multiplier = Decimal(resource["hourly_cents"]), self._multiplier(ledger)
        start, deadline = parse_stamp(resource["launch_intent_at"]), parse_stamp(resource["deadline_at"])
        accrued = reserved = burn = Decimal(0)
        for instance in self._units(resource):
            closed = instance and instance.get("absence_confirmed_at")
            end = parse_stamp(instance["absence_confirmed_at"]) if closed else now
            elapsed = Decimal(str(max(0.0, (end - start).total_seconds())))
            elapsed_minutes = (elapsed / 60).to_integral_value(rounding=ROUND_CEILING)
            accrued += hourly * elapsed_minutes / 60 * multiplier
            if not closed:
                if deadline > now:
                    grant = Decimal(str(max(0.0, (deadline - start).total_seconds())))
                    grant_minutes = (grant / 60).to_integral_value(rounding=ROUND_CEILING)
                    grant_cost = hourly * grant_minutes / 60 * multiplier
                    reserved += max(Decimal(0), grant_cost - hourly * elapsed_minutes / 60 * multiplier)
                burn += hourly * multiplier
        return accrued, reserved, burn

    def _budget(self, ledger, now):
        accrued = reserved = burn = Decimal(0)
        for resource in ledger["resources"].values():
            a, r, b = self._costs(ledger, resource, now)
            accrued, reserved, burn = accrued + a, reserved + r, burn + b

        def cutoff(limit):
            if not burn:
                return None
            seconds = max(Decimal(0), Decimal(limit) - accrued) / burn * 3600
            return stamp(now + timedelta(seconds=float(seconds)))

        return {
            "accrued": accrued,
            "reserved": reserved,
            "burn": burn,
            "stop_at": cutoff(ledger["budget"]["automatic_stop_cents_including_tax"]),
            "hard_at": cutoff(ledger["budget"]["hard_cap_cents_including_tax"]),
        }

    @staticmethod
    def _tags(instance):
        return {item.get("key"): item.get("value") for item in instance.get("tags", []) if item.get("key")}

    def _reconcile(self, ledger, live, now):
        live_by_id = {item["id"]: item for item in live}
        for label, resource in ledger["resources"].items():
            for item in live:
                tags = self._tags(item)
                if (
                    item.get("name") == label
                    and tags.get("managed-by") == MANAGED_BY
                    and tags.get("owner-token") == ledger["owner_token"]
                    and tags.get("node-label") == label
                ):
                    resource["instances"].setdefault(
                        item["id"],
                        {
                            "id": item["id"], "ownership_source": "exact_label_reconciliation",
                            "first_seen_at": stamp(now), "termination_requested_at": None,
                            "absence_confirmed_at": None,
                        },
                    )
            for instance_id, tracked in resource["instances"].items():
                item = live_by_id.get(instance_id)
                if item:
                    tracked.update(
                        {"ip": item.get("ip"), "provider_status": item.get("status"),
                         "last_seen_at": stamp(now), "absence_confirmed_at": None}
                    )
                    tracked["first_seen_at"] = tracked.get("first_seen_at") or stamp(now)
                elif tracked.get("first_seen_at") or tracked.get("termination_requested_at"):
                    tracked["provider_status"] = "absent"
                    tracked["absence_confirmed_at"] = tracked.get("absence_confirmed_at") or stamp(now)
            instances = list(resource["instances"].values())
            if instances and all(item.get("absence_confirmed_at") for item in instances):
                resource["lifecycle_state"] = "stopped"
            elif instances:
                resource["lifecycle_state"] = (
                    "terminating" if any(item.get("provider_status") == "terminating" for item in instances)
                    else "active"
                )
            elif resource["lifecycle_state"] == "launch_request_started":
                resource["lifecycle_state"] = "launch_uncertain"
            elif resource["lifecycle_state"] == "launch_planned":
                resource["lifecycle_state"] = "launch_failed"
                resource["launch_error"] = "launch process ended before this request started"
            resource["last_reconciled_at"] = stamp(now)

    def _offer(self, name, region):
        offers = self.api.instance_types()
        if not isinstance(offers, dict) or name not in offers:
            raise ValueError(f"Lambda does not currently list instance type {name}")
        offer = offers[name]
        if region not in {item["name"] for item in offer.get("regions_with_capacity_available", [])}:
            raise ValueError(f"{name} does not currently have capacity in {region}")
        details = offer["instance_type"]
        return int(details["price_cents_per_hour"]), details

    def launch(self, job, instance_type, region, ssh_key, count, approved_hours, workspace_id=None):
        if count < 1 or approved_hours <= 0:
            raise ValueError("count and approved hours must be positive")
        with self.store.locked() as tx:
            ledger, now = self._ledger(tx), self.clock()
            self._reconcile(ledger, self.api.instances(), now)
            if any(
                resource["lifecycle_state"] not in TERMINAL_STATES
                and parse_stamp(resource["deadline_at"]) <= now
                for resource in ledger["resources"].values()
            ):
                raise BudgetError("cannot launch while an owned resource is past its deadline")
            hourly_cents, _ = self._offer(instance_type, region)
            budget = self._budget(ledger, now)
            grant_minutes = (
                Decimal(str(approved_hours)) * 60
            ).to_integral_value(rounding=ROUND_CEILING)
            added = Decimal(hourly_cents) * grant_minutes / 60 * count * self._multiplier(ledger)
            projected = budget["accrued"] + budget["reserved"] + added
            limit = Decimal(ledger["budget"]["operational_cents_including_tax"])
            if projected > limit:
                raise BudgetError(f"grant projects ${dollars(projected):.2f}, above ${dollars(limit):.2f}")
            short = job_slug(job)
            job_id = f"{now:%Y%m%d}-{short}-{uuid.uuid4().hex[:6]}"
            labels = [
                f"soe-wide-{now:%Y%m%d}-{short[:12]}-{index:02d}-{uuid.uuid4().hex[:8]}"
                for index in range(1, count + 1)
            ]
            ledger["jobs"][job_id] = {
                "job_id": job_id, "name": job, "created_at": stamp(now), "resource_labels": labels
            }
            for label in labels:
                intent = self.clock()
                ledger["resources"][label] = {
                    "provider": "lambda", "job_id": job_id, "label": label,
                    "instance_type": instance_type, "region": region, "hourly_cents": hourly_cents,
                    "launch_intent_at": stamp(intent), "approved_hours": approved_hours,
                    "deadline_at": stamp(intent + timedelta(hours=approved_hours)),
                    "lifecycle_state": "launch_planned", "launch_error": None, "instances": {},
                }
            tx.save()
            results = []
            for label in labels:
                resource = ledger["resources"][label]
                if self.launch_interval and ledger.get("last_launch_request_at"):
                    elapsed = (self.clock() - parse_stamp(ledger["last_launch_request_at"])).total_seconds()
                    if elapsed < self.launch_interval:
                        self.sleeper(self.launch_interval - elapsed)
                resource["lifecycle_state"] = "launch_request_started"
                resource["launch_request_started_at"] = stamp(self.clock())
                ledger["last_launch_request_at"] = resource["launch_request_started_at"]
                tx.save()
                payload = {
                    "region_name": region, "instance_type_name": instance_type,
                    "ssh_key_names": [ssh_key], "file_system_names": [], "name": label,
                    "tags": [
                        {"key": "managed-by", "value": MANAGED_BY},
                        {"key": "owner-token", "value": ledger["owner_token"]},
                        {"key": "node-label", "value": label},
                    ],
                }
                if workspace_id:
                    payload["workspace_id"] = workspace_id
                try:
                    response = self.api.launch(payload)
                    ids = response.get("instance_ids")
                    if not isinstance(ids, list) or not ids:
                        raise LambdaAPIError("Lambda launch response did not contain instance IDs")
                    for instance_id in ids:
                        resource["instances"][instance_id] = {
                            "id": instance_id, "ip": None, "provider_status": "awaiting-visibility",
                            "ownership_source": "launch_response", "first_seen_at": None,
                            "last_seen_at": None, "termination_requested_at": None,
                            "absence_confirmed_at": None,
                        }
                    resource["lifecycle_state"] = "awaiting_visibility"
                    if len(ids) != 1:
                        resource["launch_error"] = f"single launch returned {len(ids)} IDs; all remain owned"
                    results.append({"label": label, "instance_ids": ids, "state": resource["lifecycle_state"]})
                except LambdaAPIError as exc:
                    resource["launch_error"] = str(exc)
                    resource["lifecycle_state"] = "launch_failed" if exc.definitive_rejection else "launch_uncertain"
                    results.append({"label": label, "instance_ids": [], "state": resource["lifecycle_state"], "error": str(exc)})
                tx.save()
            try:
                self._reconcile(ledger, self.api.instances(), self.clock())
                tx.save()
            except LambdaAPIError:
                pass
            return {"job_id": job_id, "launches": results, "status": self._status(ledger, self.clock())}

    @staticmethod
    def _owned(ledger):
        return {
            instance_id: (resource, instance)
            for resource in ledger["resources"].values()
            for instance_id, instance in resource["instances"].items()
        }

    def _terminate(self, tx, ledger, ids):
        owned = self._owned(ledger)
        unknown = sorted(set(ids) - set(owned))
        if unknown:
            raise ValueError(f"refusing to release unowned Lambda IDs: {', '.join(unknown)}")
        requested_at, pending = stamp(self.clock()), []
        for instance_id in dict.fromkeys(ids):
            resource, instance = owned[instance_id]
            if not instance.get("absence_confirmed_at"):
                instance["termination_requested_at"] = requested_at
                resource["lifecycle_state"] = "terminating"
                pending.append(instance_id)
        tx.save()
        if not pending:
            return {"requested_ids": [], "provider_response_ids": []}
        try:
            response = self.api.terminate(pending)
            returned = {
                item["id"] for item in response.get("terminated_instances", []) if item.get("id")
            }
            for instance_id in pending:
                instance = owned[instance_id][1]
                instance["termination_response_at"] = stamp(self.clock())
                if instance_id not in returned:
                    instance["termination_error"] = "Lambda response omitted this requested ID"
            tx.save()
            return {"requested_ids": pending, "provider_response_ids": sorted(returned)}
        except LambdaAPIError as exc:
            for instance_id in pending:
                owned[instance_id][1]["termination_error"] = str(exc)
            tx.save()
            return {"requested_ids": pending, "provider_response_ids": [], "error": str(exc)}

    def _status(self, ledger, now):
        raw = self._budget(ledger, now)
        budget = {
            "estimated_charged_dollars_including_tax": dollars(raw["accrued"]),
            "remaining_grant_dollars_including_tax": dollars(raw["reserved"]),
            "projected_grant_total_dollars_including_tax": dollars(raw["accrued"] + raw["reserved"]),
            "current_burn_dollars_per_hour_including_tax": dollars(raw["burn"]),
            "operational_limit_dollars": ledger["budget"]["operational_cents_including_tax"] / 100,
            "automatic_stop_dollars": ledger["budget"]["automatic_stop_cents_including_tax"] / 100,
            "hard_cap_dollars": ledger["budget"]["hard_cap_cents_including_tax"] / 100,
            "tax_cushion_percent": ledger["budget"]["tax_cushion_basis_points"] / 100,
            "budget_stop_deadline": raw["stop_at"],
            "hard_cutoff_deadline": raw["hard_at"],
            "estimate_basis": (
                "Each instance is rounded up to Lambda's one-minute billing increment from launch intent "
                "through confirmed absence. "
                "Projected total includes every open node's unopened approved grant and the tax cushion."
            ),
        }
        resources = []
        for resource in ledger["resources"].values():
            accrued, reserved, _ = self._costs(ledger, resource, now)
            present = [
                instance_id for instance_id, item in resource["instances"].items()
                if not item.get("absence_confirmed_at")
            ]
            absences = [
                item["absence_confirmed_at"] for item in resource["instances"].values()
                if item.get("absence_confirmed_at")
            ]
            resources.append(
                {
                    "job_id": resource["job_id"], "label": resource["label"],
                    "instance_ids": sorted(resource["instances"]),
                    "present_instance_ids": sorted(present),
                    "lifecycle_state": resource["lifecycle_state"],
                    "instance_type": resource["instance_type"], "region": resource["region"],
                    "hourly_dollars_pre_tax": resource["hourly_cents"] / 100,
                    "launch_intent_at": resource["launch_intent_at"],
                    "approved_hours": resource["approved_hours"], "deadline_at": resource["deadline_at"],
                    "estimated_charged_dollars_including_tax": dollars(accrued),
                    "remaining_grant_dollars_including_tax": dollars(reserved),
                    "ips": {
                        instance_id: item["ip"] for instance_id, item in resource["instances"].items()
                        if item.get("ip")
                    },
                    "absence_confirmed_at": max(absences, default=None),
                    "launch_error": resource.get("launch_error"),
                }
            )
        return {
            "as_of": stamp(now), "provider": "lambda", "budget": budget,
            "resources": sorted(resources, key=lambda item: item["label"]),
        }

    def status(self):
        with self.store.locked() as tx:
            ledger, now = self._ledger(tx), self.clock()
            self._reconcile(ledger, self.api.instances(), now)
            tx.save()
            return self._status(ledger, now)

    def extend(self, grants):
        if not grants:
            raise ValueError("at least one grant is required")
        with self.store.locked() as tx:
            ledger, now = self._ledger(tx), self.clock()
            self._reconcile(ledger, self.api.instances(), now)
            owned = self._owned(ledger)
            unknown = sorted(set(grants) - set(owned))
            if unknown:
                raise ValueError(f"cannot extend unowned Lambda IDs: {', '.join(unknown)}")
            changes, by_label = [], {}
            for instance_id, total_hours in grants.items():
                resource, instance = owned[instance_id]
                if instance.get("absence_confirmed_at"):
                    raise ValueError(f"cannot extend stopped instance {instance_id}")
                previous = float(resource["approved_hours"])
                if total_hours <= previous:
                    raise ValueError(f"extension for {instance_id} must exceed {previous:g} hours")
                if resource["label"] in by_label and by_label[resource["label"]][1] != total_hours:
                    raise ValueError("all IDs for one resource require the same total grant")
                by_label[resource["label"]] = (resource, total_hours)
                changes.append(
                    {"instance_id": instance_id, "old_approved_hours": previous,
                     "new_approved_hours": total_hours}
                )
            old = {}
            for label, (resource, total_hours) in by_label.items():
                old[label] = (resource["approved_hours"], resource["deadline_at"])
                resource["approved_hours"] = total_hours
                resource["deadline_at"] = stamp(
                    parse_stamp(resource["launch_intent_at"]) + timedelta(hours=total_hours)
                )
            raw = self._budget(ledger, now)
            projected = raw["accrued"] + raw["reserved"]
            limit = Decimal(ledger["budget"]["operational_cents_including_tax"])
            if projected > limit:
                for label, values in old.items():
                    ledger["resources"][label]["approved_hours"], ledger["resources"][label]["deadline_at"] = values
                raise BudgetError(f"extensions project ${dollars(projected):.2f}, above ${dollars(limit):.2f}")
            tx.save()
            return {"grants": changes, "status": self._status(ledger, now)}

    def release(self, ids, wait_seconds=180, poll_seconds=5):
        ids = list(dict.fromkeys(ids))
        if not ids:
            raise ValueError("at least one instance ID is required")
        with self.store.locked() as tx:
            ledger = self._ledger(tx)
            self._reconcile(ledger, self.api.instances(), self.clock())
            request = self._terminate(tx, ledger, ids)
        end = time.monotonic() + max(0, wait_seconds)
        while True:
            status = self.status()
            present = {
                instance_id for resource in status["resources"]
                for instance_id in resource["present_instance_ids"]
            }
            remaining = sorted(set(ids) & present)
            if not remaining:
                return {"release": request, "confirmed_absent_ids": sorted(ids), "status": status}
            if time.monotonic() >= end:
                return {
                    "release": request, "confirmed_absent_ids": [],
                    "still_present_ids": remaining, "status": status,
                }
            self.sleeper(min(poll_seconds, max(0, end - time.monotonic())))

    def watch_once(self, poll_seconds):
        with self.store.locked() as tx:
            ledger, now = self._ledger(tx), self.clock()
            self._reconcile(ledger, self.api.instances(), now)
            raw = self._budget(ledger, now)
            next_poll = raw["accrued"] + raw["burn"] * Decimal(str(poll_seconds)) / 3600
            stop = Decimal(ledger["budget"]["automatic_stop_cents_including_tax"])
            hard = Decimal(ledger["budget"]["hard_cap_cents_including_tax"])
            due, reasons = set(), []
            if next_poll >= stop:
                reasons.append("automatic spending stop")
                due.update(
                    instance_id for resource in ledger["resources"].values()
                    for instance_id, item in resource["instances"].items()
                    if not item.get("absence_confirmed_at")
                )
            if raw["accrued"] >= hard:
                reasons.append("hard spending cutoff")
                due.update(
                    instance_id for resource in ledger["resources"].values()
                    for instance_id, item in resource["instances"].items()
                    if not item.get("absence_confirmed_at")
                )
            for resource in ledger["resources"].values():
                if parse_stamp(resource["deadline_at"]) <= now:
                    reasons.append(f"node deadline {resource['label']}")
                    due.update(
                        instance_id for instance_id, item in resource["instances"].items()
                        if not item.get("absence_confirmed_at")
                    )
            termination = self._terminate(tx, ledger, sorted(due)) if due else None
            tx.save()
            return {
                "reasons": sorted(set(reasons)), "termination": termination,
                "status": self._status(ledger, now),
            }

    def watch(self, poll_seconds, max_watch_hours):
        if poll_seconds <= 0 or max_watch_hours <= 0:
            raise ValueError("poll seconds and max watch hours must be positive")
        end, errors, last = time.monotonic() + max_watch_hours * 3600, [], None
        while time.monotonic() < end:
            try:
                last = self.watch_once(poll_seconds)
                resources = last["status"]["resources"]
                if resources and all(item["lifecycle_state"] in TERMINAL_STATES for item in resources):
                    return {"watch_state": "all-resources-closed", "errors": errors, **last}
            except (LambdaAPIError, OSError, ValueError) as exc:
                errors.append({"at": stamp(self.clock()), "error": str(exc)})
            remaining = end - time.monotonic()
            if remaining > 0:
                self.sleeper(min(poll_seconds, remaining))
        try:
            status = self.status()
            ids = [
                instance_id for resource in status["resources"]
                for instance_id in resource["present_instance_ids"]
            ]
            final = self.release(ids, min(180, poll_seconds * 2), poll_seconds) if ids else {"status": status}
        except (LambdaAPIError, OSError, ValueError) as exc:
            errors.append({"at": stamp(self.clock()), "error": str(exc)})
            final = {"status": last["status"] if last else None}
        return {"watch_state": "finite-watch-expired", "errors": errors, **final}

    def recovery_plan(self):
        with self.store.locked() as tx:
            ledger = self._ledger(tx)
            return {
                "owner_token": ledger["owner_token"],
                "resources": [
                    {"label": item["label"], "instance_ids": sorted(item["instances"]),
                     "deadline_at": item["deadline_at"], "state": item["lifecycle_state"]}
                    for item in ledger["resources"].values()
                    if item["lifecycle_state"] not in TERMINAL_STATES
                ],
                "strategy": (
                    "Before launch, arrange an independent host or operator to terminate these exact IDs "
                    "or exact owner-token and node-label matches in Lambda by their deadlines. Copy every "
                    "grant extension to that independent monitor."
                ),
                "limitation": (
                    "Lambda exposes no keyless in-guest terminate operation. Guest shutdown is not proof "
                    "that billing stopped. Local or provider network failure can exceed every local estimate "
                    "until an independent operator reaches Lambda."
                ),
            }


def read_api_key():
    return API_KEY_PATH.read_text(encoding="utf-8").strip()


def parse_grants(values):
    grants = {}
    for value in values:
        try:
            instance_id, hours = value.rsplit("=", 1)
            grants[instance_id] = float(hours)
        except ValueError:
            raise ValueError(f"invalid grant {value!r}; expected INSTANCE_ID=TOTAL_HOURS") from None
    return grants


def make_parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    result.add_argument("--operational-limit", type=float)
    result.add_argument("--automatic-stop", type=float)
    result.add_argument("--hard-cap", type=float)
    result.add_argument("--tax-cushion-percent", type=float)
    commands = result.add_subparsers(dest="command", required=True)

    launch = commands.add_parser("launch")
    launch.add_argument("--job", required=True)
    launch.add_argument("--instance-type", required=True)
    launch.add_argument("--region", required=True)
    launch.add_argument("--ssh-key", required=True)
    launch.add_argument("--count", type=int, default=1)
    launch.add_argument("--approved-hours", type=float, required=True)
    launch.add_argument("--workspace-id")
    launch.add_argument("--watch-hours", type=float)

    status = commands.add_parser("status")
    status.add_argument("--json", action="store_true")

    extend = commands.add_parser("extend")
    extend.add_argument("--grant", action="append", required=True)

    release = commands.add_parser("release")
    release.add_argument("--id", action="append")
    release.add_argument("--all", action="store_true")
    release.add_argument("--wait-seconds", type=float, default=180)
    release.add_argument("--poll-seconds", type=float, default=5)

    watch = commands.add_parser("watch")
    watch.add_argument("--poll-seconds", type=float, default=15)
    watch.add_argument("--max-watch-hours", type=float, required=True)
    commands.add_parser("recovery-plan")
    return result


def main(argv=None):
    args = make_parser().parse_args(argv)
    settings = {
        "operational_cents": None if args.operational_limit is None else round(args.operational_limit * 100),
        "stop_cents": None if args.automatic_stop is None else round(args.automatic_stop * 100),
        "hard_cap_cents": None if args.hard_cap is None else round(args.hard_cap * 100),
        "tax_bps": None if args.tax_cushion_percent is None else round(args.tax_cushion_percent * 100),
    }
    store = LedgerStore(args.ledger.expanduser())
    if args.command == "recovery-plan":
        output = Supervisor(store, None, **settings).recovery_plan()
    else:
        supervisor = Supervisor(store, LambdaAPI(read_api_key()), **settings)
        if args.command == "launch":
            output = supervisor.launch(
                args.job, args.instance_type, args.region, args.ssh_key,
                args.count, args.approved_hours, args.workspace_id,
            )
            if args.watch_hours:
                output["watch"] = supervisor.watch(15, args.watch_hours)
        elif args.command == "status":
            output = supervisor.status()
        elif args.command == "extend":
            output = supervisor.extend(parse_grants(args.grant))
        elif args.command == "release":
            if args.all:
                status = supervisor.status()
                ids = [
                    instance_id for resource in status["resources"]
                    for instance_id in resource["present_instance_ids"]
                ]
            else:
                ids = args.id or []
            output = (
                supervisor.release(ids, args.wait_seconds, args.poll_seconds)
                if ids or not args.all else {"confirmed_absent_ids": [], "status": status}
            )
        else:
            output = supervisor.watch(args.poll_seconds, args.max_watch_hours)
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (BudgetError, LambdaAPIError, OSError, ValueError) as exc:
        print(f"wide_lambda: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
