import copy
import hashlib
import importlib
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from build_memora_context_management_system.backend.storage import SessionStore


class FakeTable:
    def __init__(self, client, name):
        self.client = client
        self.name = name
        self.action = ""
        self.rows = None
        self.field = None
        self.value = None
        self.start = 0
        self.end = None
        self.limit_count = None
        self.sort_field = None

    def select(self, columns):
        self.action = "select"
        self.columns = columns
        return self

    def insert(self, rows):
        self.action = "insert"
        self.rows = copy.deepcopy(rows if isinstance(rows, list) else [rows])
        return self

    def eq(self, field, value):
        self.field, self.value = field, value
        return self

    def limit(self, count):
        self.limit_count = count
        return self

    def order(self, field):
        self.sort_field = field
        return self

    def range(self, start, end):
        self.start, self.end = start, end
        return self

    def execute(self):
        if self.name in self.client.fail:
            raise RuntimeError(self.client.fail[self.name])
        if self.action == "insert":
            self.client.tables[self.name].extend(copy.deepcopy(self.rows))
            self.client.inserts.append((self.name, copy.deepcopy(self.rows)))
            return SimpleNamespace(data=copy.deepcopy(self.rows))
        rows = copy.deepcopy(self.client.tables[self.name])
        if self.field is not None:
            rows = [r for r in rows if r.get(self.field) == self.value]
        if self.sort_field:
            rows.sort(key=lambda r: r[self.sort_field])
        if self.end is not None:
            rows = rows[self.start : self.end + 1]
        if self.limit_count is not None:
            rows = rows[: self.limit_count]
        return SimpleNamespace(data=rows)


class FakeClient:
    def __init__(self):
        self.tables = {
            name: []
            for name in (
                "profiles",
                "sessions",
                "session_events",
                "session_metrics",
                "benchmark_runs",
                "benchmark_tasks",
            )
        }
        self.inserts = []
        self.fail = {}
        self.queries = []

    def table(self, name):
        self.queries.append(name)
        return FakeTable(self, name)


def configured_store(monkeypatch, client):
    monkeypatch.setenv("SUPABASE_URL", "https://example.invalid")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "test-service-role")
    store = SessionStore()
    store.client = client
    return store


def test_schema_checks_profiles_and_all_tables_without_writes(monkeypatch):
    client = FakeClient()
    store = configured_store(monkeypatch, client)
    assert store.check_schema() == "available"
    assert client.queries == list(client.tables)
    assert client.inserts == []


def test_missing_profiles_marks_schema_unavailable(monkeypatch):
    client = FakeClient()
    client.fail["profiles"] = "PGRST205"
    store = configured_store(monkeypatch, client)
    assert store.check_schema() == "unavailable_tables"
    assert not client.inserts


def test_session_rows_auth_and_fresh_store_reads(monkeypatch):
    client = FakeClient()
    store = configured_store(monkeypatch, client)
    created = store.create("API_KEY=do-not-store")
    sid, token = created["id"], created["session_token"]
    session_row = client.tables["sessions"][0]
    assert set(session_row) == {"id", "label", "token_hash", "created_at"}
    assert (
        session_row["token_hash"] == hashlib.sha256(token.encode()).hexdigest()
    )
    assert token not in repr(client.tables)
    assert token not in repr(store.sessions)
    assert "do-not-store" not in session_row["label"]
    assert client.inserts[0][0] == "sessions"
    assert "token_hash" not in store.get(sid, token)
    with pytest.raises(HTTPException) as denied:
        store.get(sid, "not-the-token")
    assert denied.value.status_code == 404

    store.add_event(
        sid,
        {
            "type": "decision",
            "step": 2,
            "variant": "memora",
            "item_id": "step-2",
            "action": "DROP",
            "before_tokens": 15,
        },
    )
    store.add_metric(
        sid,
        {
            "type": "chat",
            "step": 2,
            "before_tokens": 15,
            "estimated_cost_usd": None,
        },
    )
    assert [name for name, _ in client.inserts] == [
        "sessions",
        "session_events",
        "session_metrics",
    ]
    event_row = client.tables["session_events"][0]
    metric_row = client.tables["session_metrics"][0]
    assert set(event_row) == {
        "id",
        "session_id",
        "event_type",
        "step",
        "payload",
        "created_at",
    }
    assert event_row["event_type"] == "decision"
    assert event_row["step"] == 2
    assert event_row["payload"] == {
        "variant": "memora",
        "item_id": "step-2",
        "action": "DROP",
        "before_tokens": 15,
    }
    assert set(metric_row) == {
        "id",
        "session_id",
        "step",
        "metrics",
        "created_at",
    }
    assert metric_row["metrics"] == {
        "type": "chat",
        "before_tokens": 15,
        "estimated_cost_usd": None,
    }

    restarted = configured_store(monkeypatch, client)
    assert restarted.get_events(sid) == store.get_events(sid)
    assert restarted.get_metrics(sid) == store.get_metrics(sid)
    assert restarted.get(sid, token) == {
        k: session_row[k] for k in ("id", "label", "created_at")
    }
    assert restarted.get_events(sid) == store.get_events(sid)
    assert restarted.get_metrics(sid) == store.get_metrics(sid)
    with pytest.raises(HTTPException):
        restarted.get(sid, "wrong")


def test_paginated_remote_events_after_restart(monkeypatch):
    client = FakeClient()
    store = configured_store(monkeypatch, client)
    session = store.create("pagination")
    sid = session["id"]
    client.tables["session_events"] = [
        {
            "id": f"event-{index}",
            "session_id": sid,
            "event_type": "execution",
            "step": index % 10,
            "payload": {"prompt_tokens": index},
            "created_at": f"2026-01-01T00:{index // 60:02}:{index % 60:02}+00:00",
        }
        for index in range(1001)
    ]
    restarted = configured_store(monkeypatch, client)
    assert len(restarted.get_events(sid)) == 1001
    assert restarted.get_events(sid)[-1]["prompt_tokens"] == 1000


def test_recursive_secret_scrubbing_and_local_remote_parity(monkeypatch):
    client = FakeClient()
    store = configured_store(monkeypatch, client)
    session = store.create("safe")
    sid, token = session["id"], session["session_token"]
    secret = "sk-abcdefghijklmnopqrstuvwx"
    store.add_event(
        sid,
        {
            "type": "optimization",
            "status": "optimized",
            "api_key": secret,
            "decisions": [
                {
                    "action": "KEEP",
                    "reason": "protected",
                    "session_token": token,
                    "nested": {
                        "password": secret,
                        "content": f"user said {secret}",
                        "tokens": 5,
                    },
                }
            ],
        },
    )
    store.add_metric(
        sid,
        {
            "type": "chat",
            "before_tokens": 5,
            "authentication": {
                "token": token,
                "deep": [{"apiKey": secret, "authorization": token}],
            },
            "prompt": f"API_KEY={secret}",
            "llm_status": "success",
        },
    )
    data = repr(client.tables)
    assert secret not in data and token not in data
    assert secret not in repr(store.events) and token not in repr(store.metrics)
    event = client.tables["session_events"][0]
    assert "api_key" not in event["payload"]
    assert event["payload"]["decisions"][0]["nested"] == {
        "content": "[REDACTED]",
        "tokens": 5,
    }
    assert (
        client.tables["session_metrics"][0]["metrics"]["prompt"] == "[REDACTED]"
    )
    restarted = configured_store(monkeypatch, client)
    restarted.get(sid, token)
    assert restarted.get_events(sid) == store.get_events(sid)
    assert restarted.get_metrics(sid) == store.get_metrics(sid)


def test_failed_parent_and_child_writes_fall_back_locally(monkeypatch, caplog):
    client = FakeClient()
    client.fail["sessions"] = "PGRST205"
    store = configured_store(monkeypatch, client)
    created = store.create("offline")
    sid = created["id"]
    assert store.persistence_status == "unavailable_tables"
    assert store.get(sid, created["session_token"])["id"] == sid
    store.add_event(sid, {"type": "decision", "step": 0})
    store.add_metric(sid, {"type": "chat", "before_tokens": 9})
    assert not client.inserts
    assert len(store.get_events(sid)) == len(store.get_metrics(sid)) == 1
    assert created["session_token"] not in caplog.text

    client2 = FakeClient()
    store2 = configured_store(monkeypatch, client2)
    created2 = store2.create("partial")
    client2.fail["session_events"] = "write failure"
    store2.add_event(created2["id"], {"type": "decision"})
    assert store2.persistence_status == "unavailable"
    assert len(store2.get_events(created2["id"])) == 1
    assert [name for name, _ in client2.inserts] == ["sessions"]


def test_chat_restore_auth_sanitization_and_remote_parity(monkeypatch):
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "gemini")
    monkeypatch.delenv("MAIN_LLM_MODEL", raising=False)
    module = importlib.import_module("build_memora_context_management_system.backend.api")
    from build_memora_context_management_system.backend.provider import GeminiProvider, ProviderResult

    db = FakeClient()
    session_store = configured_store(monkeypatch, db)
    monkeypatch.setattr(module, "store", session_store)
    monkeypatch.setattr(
        GeminiProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "Safe answer", 12, 4
        ),
    )
    client = TestClient(module.api)
    first = client.post("/v1/sessions", json={"label": "restore"}).json()
    second = client.post("/v1/sessions", json={"label": "other"}).json()
    sid, token = first["id"], first["session_token"]
    secret = "sk-abcdefghijklmnopqrstuvwx"
    byok = "private-short-byok-key"
    original = f"Probe status unchanged. API_KEY={secret} token={byok}"
    response = client.post(
        "/v1/chat/completions",
        headers={"X-Session-Token": token},
        json={
            "session_id": sid,
            "api_key": byok,
            "use_analyzer": False,
            "items": [
                {"id": "probe-one", "role": "tool", "content": original},
                {"id": "probe-two", "role": "tool", "content": original},
            ],
        },
    )
    assert response.status_code == 200
    events = client.get(
        f"/v1/sessions/{sid}/events", headers={"X-Session-Token": token}
    ).json()["events"]
    decisions = [event for event in events if event["type"] == "decision"]
    assert len(decisions) == 2
    assert [event["action"] for event in decisions] == ["KEEP", "DROP"]
    dropped = decisions[1]
    assert dropped["item_id"] == dropped["original_item"]["id"] == "probe-two"
    assert dropped["before_tokens"] > dropped["after_tokens"] == 0
    assert dropped["original_tokens"] == dropped["before_tokens"]
    assert dropped["resulting_tokens"] == 0
    assert 0 <= dropped["score"] <= 1
    assert dropped["reason"] == "exact_duplicate"
    assert dropped["timestamp"] > 0 and dropped["created_at"]
    assert (
        dropped["content_hash"]
        == hashlib.sha256(
            dropped["original_item"]["content"].encode()
        ).hexdigest()
    )
    path = f"/v1/sessions/{sid}/events/{dropped['id']}/restore"
    for headers in ({}, {"X-Session-Token": second["session_token"]}):
        assert client.get(path, headers=headers).status_code == 404
    restored = client.get(path, headers={"X-Session-Token": token})
    assert restored.status_code == 200
    assert restored.json() == {
        "action": "DROP",
        "original_item": dropped["original_item"],
    }
    for event_id in (decisions[0]["id"], events[-1]["id"], "missing"):
        assert (
            client.get(
                f"/v1/sessions/{sid}/events/{event_id}/restore",
                headers={"X-Session-Token": token},
            ).status_code
            == 404
        )
    assert (
        client.get(
            f"/v1/sessions/{second['id']}/events/{dropped['id']}/restore",
            headers={"X-Session-Token": second["session_token"]},
        ).status_code
        == 404
    )
    assert secret not in repr(db.tables)
    assert byok not in repr(db.tables)
    assert secret not in restored.text and byok not in restored.text
    restarted = configured_store(monkeypatch, db)
    monkeypatch.setattr(module, "store", restarted)
    assert (
        client.get(path, headers={"X-Session-Token": token}).json()
        == restored.json()
    )


def test_compressed_item_restore_uses_preoptimization_content(monkeypatch):
    module = importlib.import_module("build_memora_context_management_system.backend.api")
    from build_memora_context_management_system.backend.config import Settings
    from build_memora_context_management_system.backend.models import ContextItem
    from build_memora_context_management_system.backend.optimizer import optimize
    from build_memora_context_management_system.backend.provider import ProviderResult
    from build_memora_context_management_system.backend.storage import decision_event

    db = FakeClient()
    session_store = configured_store(monkeypatch, db)
    monkeypatch.setattr(module, "store", session_store)
    session = session_store.create("compressed")
    original = ContextItem(
        id="note",
        role="tool",
        content="First observation. " + "Additional details here. " * 90,
    )

    class Analyzer:
        def complete(self, prompt, api_key=None, json_mode=False):
            return ProviderResult(
                '{"decisions":[{"id":"note","action":"COMPRESS"}]}', 20, 10
            )

    result = optimize(
        [original],
        Settings(roi_min_savings=0, roi_min_ratio=0),
        provider=Analyzer(),
    )
    assert result.decisions[0].action == "COMPRESS"
    session_store.add_event(
        session["id"], decision_event(result.decisions[0], original)
    )
    event = session_store.get_events(session["id"])[0]
    response = TestClient(module.api).get(
        f"/v1/sessions/{session['id']}/events/{event['id']}/restore",
        headers={"X-Session-Token": session["session_token"]},
    )
    assert response.status_code == 200
    assert response.json()["original_item"]["content"] == original.content
    assert len(response.json()["original_item"]["content"]) > len(
        result.items[0].content
    )


def test_deterministic_decision_restore(monkeypatch):
    module = importlib.import_module("build_memora_context_management_system.backend.api")
    from build_memora_context_management_system.backend.config import Settings
    from build_memora_context_management_system.backend.engine import TASKS, run_pair

    db = FakeClient()
    session_store = configured_store(monkeypatch, db)
    monkeypatch.setattr(module, "store", session_store)
    session = session_store.create("demo")
    run_pair(TASKS[0], Settings(), session_store, session["id"])
    decisions = [
        event
        for event in session_store.get_events(session["id"])
        if event["type"] == "decision"
    ]
    assert decisions
    assert all(event["action"] in ("COMPRESS", "DROP") for event in decisions)
    assert all(
        event["content_hash"] and event["timestamp"] for event in decisions
    )
    first = decisions[0]
    response = TestClient(module.api).get(
        f"/v1/sessions/{session['id']}/events/{first['id']}/restore",
        headers={"X-Session-Token": session["session_token"]},
    )
    assert response.status_code == 200
    assert response.json()["original_item"] == first["original_item"]


def report():
    tasks = []
    for task_id in ("one", "two"):
        runs = []
        for index in range(2):
            runs.append(
                {
                    "baseline": {
                        "prompt_tokens": 100 + index,
                        "execution_ms": 1.2 + index,
                        "llm_status": "not_attempted",
                    },
                    "memora": {
                        "prompt_tokens": 50 + index,
                        "execution_ms": 2.3 + index,
                        "llm_status": "not_attempted",
                    },
                    "provider_status": "not_attempted",
                    "provider_usage": None,
                }
            )
        tasks.append(
            {
                "task_id": task_id,
                "repeats": 2,
                "runs": runs,
                "mean_baseline_tokens": 100.5,
                "mean_memora_tokens": 50.5,
                "mean_baseline_ms": 1.7,
                "mean_memora_ms": 2.8,
            }
        )
    return {
        "tasks": tasks,
        "task_count": 2,
        "repeats": 2,
        "execution_type": "deterministic_agent",
        "provider_probe_note": "No probe",
    }


def test_benchmark_exact_header_and_all_measurements(monkeypatch):
    client = FakeClient()
    store = configured_store(monkeypatch, client)
    result = report()
    store.save_benchmark(result)
    header = client.tables["benchmark_runs"][0]
    rows = client.tables["benchmark_tasks"]
    assert set(header) == {
        "id",
        "status",
        "repeats",
        "config",
        "summary",
        "created_at",
        "completed_at",
    }
    assert header["status"] == "completed" and header["repeats"] == 2
    assert header["summary"]["tasks"][0]["mean_baseline_tokens"] == 100.5
    assert len(rows) == 8
    assert (
        len({(r["task_key"], r["repeat_index"], r["mode"]) for r in rows}) == 8
    )
    assert all(
        set(r)
        == {
            "id",
            "run_id",
            "task_key",
            "repeat_index",
            "mode",
            "status",
            "metrics",
            "created_at",
        }
        for r in rows
    )
    assert all(
        r["run_id"] == header["id"] and r["status"] == "completed" for r in rows
    )
    assert rows[3]["metrics"]["prompt_tokens"] == 51
    assert [name for name, _ in client.inserts] == [
        "benchmark_runs",
        "benchmark_tasks",
    ]
    client.fail["benchmark_tasks"] = "failure"
    store.save_benchmark(result)
    assert store.persistence_status == "unavailable"


def test_llm_benchmark_persistence_marks_incomplete_arms(monkeypatch):
    from build_memora_context_management_system.backend.config import Settings
    from build_memora_context_management_system.backend.engine import TASKS, run_llm_benchmark
    from build_memora_context_management_system.backend.provider import ProviderFailure, ProviderResult

    class PartiallyFailing:
        def __init__(self):
            self.main_calls = 0

        def complete(self, prompt, api_key=None, json_mode=False):
            if json_mode:
                return ProviderResult('{"decisions":[]}', 2, 1)
            self.main_calls += 1
            if self.main_calls == 1:
                raise ProviderFailure("timeout", ProviderResult("", 3, 0))
            return ProviderResult("Hypothesis", 10, 2)

    import build_memora_context_management_system.backend.engine as engine

    monkeypatch.setattr(engine, "TASKS", TASKS[:1])
    report = run_llm_benchmark(
        3, Settings(roi_min_savings=100000), PartiallyFailing(), max_steps=1
    )
    client = FakeClient()
    store = configured_store(monkeypatch, client)
    store.save_benchmark(report)
    assert client.tables["benchmark_runs"][0]["status"] == "failed"
    rows = client.tables["benchmark_tasks"]
    assert len(rows) == 6
    assert rows[0]["mode"] == "baseline" and rows[0]["status"] == "failed"
    assert rows[0]["metrics"]["main_total_tokens"] == 3
    assert rows[1]["mode"] == "memora" and rows[1]["status"] == "completed"
    assert all(row["status"] == "completed" for row in rows[2:])
    assert (
        client.tables["benchmark_runs"][0]["summary"]["tasks"][0][
            "failed_attempts"
        ]
        == 1
    )


def test_api_hands_full_benchmark_report_to_storage(monkeypatch):
    module = importlib.import_module("build_memora_context_management_system.backend.api")
    expected = report()
    received = []
    monkeypatch.setattr(module, "benchmark", lambda *args: expected)
    monkeypatch.setattr(
        module.store, "save_benchmark", lambda row: received.append(row)
    )
    response = TestClient(module.api).post(
        "/v1/benchmarks/run", json={"repeats": 3}
    )
    assert response.status_code == 200
    assert received == [expected]
    assert response.json()["tasks"][0]["runs"] == expected["tasks"][0]["runs"]
