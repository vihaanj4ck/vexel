import hashlib
import logging
import os
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import HTTPException

from build_memora_context_management_system.backend.config import (
    _redact_text,
    env_int,
)
from build_memora_context_management_system.backend.models import ContextItem, Decision
from build_memora_context_management_system.backend.optimizer import redact
from build_memora_context_management_system.backend.security import is_valid_uuid


_SECRET_KEYS = {
    "apikey",
    "geminiapikey",
    "googleapikey",
    "sessiontoken",
    "token",
    "tokenhash",
    "authorization",
    "password",
    "secret",
    "bearer",
    "credential",
    "privatekey",
    "accesskey",
}
_PRIVATE_CONTENT = {"content", "prompt", "answer", "response", "raw", "text"}
_SAFE_VALUES = {
    "type",
    "event_type",
    "variant",
    "action",
    "reason",
    "status",
    "llm_status",
    "pricing_status",
    "execution_type",
    "provider_status",
    "task_id",
    "task_key",
    "mode",
    "kind",
    "role",
    "model",
    "provider",
    "category",
}
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")
_SAFE_VALUE = re.compile(r"^[a-zA-Z0-9_.:-]{1,64}$")
_OPAQUE_SECRET = re.compile(
    r"(?<![\w-])(?:[A-Za-z0-9_-]{32,}|[a-fA-F0-9]{64})(?![\w-])"
)


def _scrub(value: object, key: str = "") -> object:
    if key == "original_item" and isinstance(value, dict):
        return {
            "id": _scrub(value.get("id", ""), "item_id"),
            "role": _scrub(value.get("role", ""), "role"),
            "kind": _scrub(value.get("kind", ""), "kind"),
            "step": _scrub(value.get("step", 0), "step"),
            "content": _OPAQUE_SECRET.sub(
                "[REDACTED]", redact(_redact_text(value.get("content", "")))
            ),
        }
    if isinstance(value, dict):
        return {
            str(k): _scrub(v, k)
            for k, v in value.items()
            if re.sub(r"[^a-z0-9]", "", str(k).lower()) not in _SECRET_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_scrub(item, key) for item in value]
    if isinstance(value, str):
        normalized = key.lower()
        if normalized == "endpoint":
            return value if value == "Gemini generateContent" else "[REDACTED]"
        if normalized == "content_hash":
            return (
                value if re.fullmatch(r"[0-9a-f]{64}", value) else "[REDACTED]"
            )
        if normalized in _PRIVATE_CONTENT:
            return "[REDACTED]"
        clean = _OPAQUE_SECRET.sub("[REDACTED]", redact(value))
        if normalized == "item_id":
            return (
                clean
                if clean == value and _SAFE_IDENTIFIER.fullmatch(clean)
                else hashlib.sha256(value.encode()).hexdigest()[:16]
            )
        if normalized == "item_id_hash":
            return (
                clean if re.fullmatch(r"[0-9a-f]{16}", clean) else "[REDACTED]"
            )
        if normalized in _SAFE_VALUES:
            return clean if _SAFE_VALUE.fullmatch(clean) else "[REDACTED]"
        return "[REDACTED]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return "[REDACTED]"


def decision_event(
    decision: Decision, original: ContextItem, api_key: str | None = None
) -> dict:
    content = original.content
    item_id = original.id
    if api_key:
        content = content.replace(api_key, "[REDACTED]")
        item_id = item_id.replace(api_key, "[REDACTED]")
    original_item = _scrub(
        {**original.model_dump(), "id": item_id, "content": content},
        "original_item",
    )
    return {
        "type": "decision",
        "item_id": original_item["id"],
        "action": decision.action,
        "reason": decision.reason,
        "score": decision.score,
        "before_tokens": decision.original_tokens,
        "after_tokens": decision.resulting_tokens,
        "original_tokens": decision.original_tokens,
        "resulting_tokens": decision.resulting_tokens,
        "timestamp": int(time.time()),
        "content_hash": hashlib.sha256(
            original_item["content"].encode()
        ).hexdigest(),
        "original_item": original_item,
    }


def _session_not_found() -> HTTPException:
    return HTTPException(
        status_code=404,
        detail={
            "code": "session_not_found",
            "message": "Session not found or access denied",
        },
    )


def _public_session(row: dict) -> dict:
    return {
        key: row[key] for key in ("id", "label", "created_at") if key in row
    }


def _is_request_error(error: Exception) -> bool:
    """True when the database rejected THIS request's data (PostgreSQL data
    exception / integrity constraint classes 22 and 23, PostgREST 1xx request
    errors). Those say nothing about whether persistence is available."""
    code = getattr(error, "code", None)
    return isinstance(code, str) and code.startswith(("22", "23", "PGRST1"))


class SessionStore:
    def __init__(self):
        self.lock = threading.RLock()
        self.sessions: dict[str, dict] = {}
        self.events: dict[str, list[dict]] = {}
        self.metrics: dict[str, list[dict]] = {}
        self.persistence_status = (
            "not_configured"
            if not (os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_SECRET_KEY"))
            else "unverified"
        )
        self.client = None
        # In-process bounds. Supabase is the durable store: a persisted session
        # evicted from memory is reloaded on its next authenticated access.
        self.max_sessions = env_int("MEMORA_MAX_SESSIONS", 500, 1, 100_000)
        self.session_ttl = env_int(
            "MEMORA_SESSION_TTL_SECONDS", 21_600, 60, 30 * 86_400
        )
        self.max_events = env_int(
            "MEMORA_MAX_EVENTS_PER_SESSION", 5_000, 100, 100_000
        )
        self.max_metrics = env_int(
            "MEMORA_MAX_METRICS_PER_SESSION", 1_000, 50, 100_000
        )
        self.retry_seconds = env_int(
            "MEMORA_PERSISTENCE_RETRY_SECONDS", 60, 1, 3_600
        )
        self._failed_at = 0.0

    def _maybe_recover(self) -> None:
        """After a real outage, re-verify persistence once per retry window so
        a transient failure does not disable it until restart."""
        if (
            self.persistence_status in ("unavailable", "unavailable_tables")
            and time.monotonic() - self._failed_at >= self.retry_seconds
        ):
            self.persistence_status = "unverified"

    def _expire(self) -> None:
        cutoff = time.monotonic() - self.session_ttl
        for sid in [
            s for s, row in self.sessions.items() if row.get("touched", 0) < cutoff
        ]:
            self.sessions.pop(sid, None)
            self.events.pop(sid, None)
            self.metrics.pop(sid, None)

    def _failure(self, error: Exception) -> None:
        if _is_request_error(error):
            logging.warning("persistence: request rejected by database")
            return
        diagnostic = str(error)
        missing_tables = (
            getattr(error, "code", None) in ("PGRST205", "42P01")
            or "PGRST205" in diagnostic
            or "42P01" in diagnostic
            or "schema cache" in diagnostic.lower()
        )
        status = "unavailable_tables" if missing_tables else "unavailable"
        with self.lock:
            self._failed_at = time.monotonic()
            if self.persistence_status == status:
                return
            self.persistence_status = status
            if missing_tables:
                logging.warning(
                    "persistence unavailable: required tables missing"
                )
            else:
                logging.warning(
                    "persistence unavailable: storage operation failed"
                )

    def check_schema(self) -> str:
        with self.lock:
            self._maybe_recover()
            if self.persistence_status != "unverified":
                return self.persistence_status
            try:
                if self.client is None:
                    from supabase import create_client

                    self.client = create_client(
                        os.environ["SUPABASE_URL"], os.environ["SUPABASE_SECRET_KEY"]
                    )
                for table in (
                    "profiles",
                    "sessions",
                    "session_events",
                    "session_metrics",
                    "benchmark_runs",
                    "benchmark_tasks",
                ):
                    self.client.table(table).select("id").limit(1).execute()
                self.persistence_status = "available"
            except Exception as e:
                logging.exception("Unexpected error")
                self._failure(e)
            return self.persistence_status

    def _persist(self, table: str, row: dict | list[dict]) -> bool:
        self.check_schema()
        if self.persistence_status != "available":
            return False
        try:
            self.client.table(table).insert(row).execute()
            return True
        except Exception as e:
            logging.exception("Unexpected error")
            self._failure(e)
            return False

    def create(self, label: str) -> dict:
        with self.lock:
            self._expire()
            if len(self.sessions) >= self.max_sessions:
                raise HTTPException(
                    status_code=503,
                    detail={
                        "code": "session_capacity",
                        "message": "Too many active sessions. Try again later.",
                    },
                )
        sid = str(uuid4())
        credential = secrets.token_urlsafe(32)
        token_hash = hashlib.sha256(credential.encode()).hexdigest()
        record = {
            "id": sid,
            "label": _OPAQUE_SECRET.sub("[REDACTED]", redact(label)).strip()[
                :100
            ]
            or "Untitled session",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self.lock:
            self.sessions[sid] = {
                **record,
                "token_hash": token_hash,
                "persisted": False,
                "touched": time.monotonic(),
            }
            self.events[sid] = []
            self.metrics[sid] = []
            # The parent must exist in the database before any child write is allowed.
            self.sessions[sid]["persisted"] = self._persist(
                "sessions", {**record, "token_hash": token_hash}
            )
        return {**record, "session_token": credential}

    def get(self, sid: str, token: str | None) -> dict:
        # Reject malformed IDs before they can reach memory or the database.
        if not is_valid_uuid(sid):
            raise _session_not_found()
        with self.lock:
            session = self.sessions.get(sid)
        if session is None and token:
            self.check_schema()
            if self.persistence_status == "available":
                try:
                    rows = (
                        self.client.table("sessions")
                        .select("id,label,token_hash,created_at")
                        .eq("id", sid)
                        .limit(1)
                        .execute()
                        .data
                        or []
                    )
                    if rows:
                        session = {**rows[0], "persisted": True}
                        with self.lock:
                            self.sessions[sid] = session
                            self.events.setdefault(sid, [])
                            self.metrics.setdefault(sid, [])
                except Exception as e:
                    logging.exception("Unexpected error")
                    self._failure(e)
        digest = hashlib.sha256(token.encode()).hexdigest() if token else ""
        if session is None or not secrets.compare_digest(
            session["token_hash"], digest
        ):
            raise _session_not_found()
        with self.lock:
            session["touched"] = time.monotonic()
        return _public_session(session)

    def add_event(self, sid: str, row: dict) -> None:
        now = datetime.now(timezone.utc).isoformat()
        clean = _scrub(row)
        step = row.get("step", 0)
        step = (
            step
            if isinstance(step, int)
            and not isinstance(step, bool)
            and 0 <= step <= 100000
            else 0
        )
        event = {
            "id": str(uuid4()),
            "session_id": sid,
            "created_at": now,
            "step": step,
            "type": clean.get("type", "event"),
            **{k: v for k, v in clean.items() if k not in ("type", "step")},
        }
        db_row = {
            "id": event["id"],
            "session_id": sid,
            "event_type": event["type"],
            "step": step,
            "payload": {
                k: v
                for k, v in event.items()
                if k not in ("id", "session_id", "created_at", "type", "step")
            },
            "created_at": now,
        }
        with self.lock:
            events = self.events.setdefault(sid, [])
            events.append(event)
            if len(events) > self.max_events:
                del events[: len(events) - self.max_events]
            if sid in self.sessions:
                self.sessions[sid]["touched"] = time.monotonic()
            if self.sessions.get(sid, {}).get("persisted"):
                self._persist("session_events", db_row)

    def add_metric(self, sid: str, row: dict) -> None:
        now = datetime.now(timezone.utc).isoformat()
        clean = _scrub(row)
        step = row.get("step", 0)
        step = (
            step
            if isinstance(step, int)
            and not isinstance(step, bool)
            and 0 <= step <= 100000
            else 0
        )
        metric = {
            "id": str(uuid4()),
            "session_id": sid,
            "created_at": now,
            "step": step,
            **{k: v for k, v in clean.items() if k != "step"},
        }
        db_row = {
            "id": metric["id"],
            "session_id": sid,
            "step": step,
            "metrics": {
                k: v
                for k, v in metric.items()
                if k not in ("id", "session_id", "created_at", "step")
            },
            "created_at": now,
        }
        with self.lock:
            metrics = self.metrics.setdefault(sid, [])
            metrics.append(metric)
            if len(metrics) > self.max_metrics:
                del metrics[: len(metrics) - self.max_metrics]
            if sid in self.sessions:
                self.sessions[sid]["touched"] = time.monotonic()
            if self.sessions.get(sid, {}).get("persisted"):
                self._persist("session_metrics", db_row)

    def save_benchmark(self, row: dict) -> None:
        now = datetime.now(timezone.utc).isoformat()
        run_id = str(uuid4())
        tasks = row["tasks"]
        repeats = row["repeats"]
        probes = [
            {
                "task_id": task["task_id"],
                "runs": [
                    {
                        "repeat_index": index,
                        "provider_status": run["provider_status"],
                        "provider_usage": run["provider_usage"],
                    }
                    for index, run in enumerate(task["runs"])
                ],
            }
            for task in tasks
        ]
        llm_mode = row["execution_type"] == "llm_agent"
        incomplete = llm_mode and any(
            run[mode]["llm_status"] != "success"
            for task in tasks
            for run in task["runs"]
            for mode in ("baseline", "memora")
        )
        header = {
            "id": run_id,
            "status": "failed" if incomplete else "completed",
            "repeats": repeats,
            "config": _scrub(
                {
                    "provider_probe_attempted": any(
                        run["provider_status"] != "not_attempted"
                        for task in tasks
                        for run in task["runs"]
                    )
                }
            ),
            "summary": _scrub(
                {
                    "task_count": row["task_count"],
                    "execution_type": row["execution_type"],
                    "provider_probe_note": row["provider_probe_note"],
                    "tasks": [
                        {k: v for k, v in task.items() if k != "runs"}
                        for task in tasks
                    ],
                    "provider_probes": probes,
                }
            ),
            "created_at": now,
            "completed_at": now,
        }
        measurements = [
            {
                "id": str(uuid4()),
                "run_id": run_id,
                "task_key": task["task_id"],
                "repeat_index": index,
                "mode": mode,
                "status": (
                    "completed"
                    if not llm_mode or run[mode]["llm_status"] == "success"
                    else "failed"
                ),
                "metrics": _scrub(run[mode]),
                "created_at": now,
            }
            for task in tasks
            for index, run in enumerate(task["runs"])
            for mode in ("baseline", "memora")
        ]
        if self._persist("benchmark_runs", header):
            self._persist("benchmark_tasks", measurements)

    def _read_rows(self, table: str, sid: str) -> list[dict] | None:
        self.check_schema()
        if self.persistence_status != "available":
            return None
        try:
            rows: list[dict] = []
            offset = 0
            while True:
                page = (
                    self.client.table(table)
                    .select("*")
                    .eq("session_id", sid)
                    .order("created_at")
                    .range(offset, offset + 999)
                    .execute()
                    .data
                    or []
                )
                rows.extend(page)
                if len(page) < 1000:
                    return rows
                offset += 1000
        except Exception as e:
            logging.exception("Unexpected error")
            self._failure(e)
            return None

    def get_events(self, sid: str) -> list[dict]:
        with self.lock:
            local = list(self.events.get(sid, []))
            persisted = (
                sid not in self.sessions or self.sessions[sid]["persisted"]
            )
        rows = self._read_rows("session_events", sid) if persisted else None
        if rows is None:
            return local
        remote = [
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "created_at": r["created_at"],
                "step": r["step"],
                "type": r["event_type"],
                **r["payload"],
            }
            for r in rows
        ]
        return sorted(
            {r["id"]: r for r in [*remote, *local]}.values(),
            key=lambda r: (r["created_at"], r["id"]),
        )

    def get_metrics(self, sid: str) -> list[dict]:
        with self.lock:
            local = list(self.metrics.get(sid, []))
            persisted = (
                sid not in self.sessions or self.sessions[sid]["persisted"]
            )
        rows = self._read_rows("session_metrics", sid) if persisted else None
        if rows is None:
            return local
        remote = [
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "created_at": r["created_at"],
                "step": r["step"],
                **r["metrics"],
            }
            for r in rows
        ]
        return sorted(
            {r["id"]: r for r in [*remote, *local]}.values(),
            key=lambda r: (r["created_at"], r["id"]),
        )


store = SessionStore()
