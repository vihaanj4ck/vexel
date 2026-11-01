"""Bounded PM pipeline diagnostics for eval (no secrets, no raw prompts stored)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import build_memora_context_management_system.backend.progress_memory as pm
from build_memora_context_management_system.backend.eval.product_validation.replay import (
    _item,
    build_items,
)
from build_memora_context_management_system.backend.eval.product_validation.scenario_short_live_v2 import (
    READINESS_PORT_TURN,
    USER_TURNS,
)
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.optimizer import tokens
from build_memora_context_management_system.backend.progress_memory import (
    LLMProgressAnalyzer,
    ProgressMemoryConfig,
    ProgressMemoryStore,
    build_analyzer_prompt,
    parse_ops,
    progress_memory_config,
    run_progress_memory,
)
from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.eval.product_validation.telemetry import (
    pm_analysis_observability,
)
from build_memora_context_management_system.backend.provider import (
    ProviderFailure,
    ProviderResult,
    analyzer_llm_provider,
)
from build_memora_context_management_system.backend.tests.test_progress_memory import (
    ScriptedProvider,
    item,
    op,
    run,
)

CONTROLLED_ASSISTANT_STUB = "Acknowledged turn {n}."
_EMPTY_APPLY_COUNTS = {
    "CREATE": 0,
    "UPDATE": 0,
    "INVALIDATE": 0,
    "UNCHANGED": 0,
    "REJECTED": 0,
}


def _prompt_digest(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def _payload_items(history: list[dict], turn_n: int) -> list[ContextItem]:
    user = _item(f"u-{turn_n}", "user", USER_TURNS[turn_n - 1].content, turn_n)
    payload = build_items(history, user)
    return [ContextItem.model_validate(row) for row in payload]


def _invoke_pm(
    store: ProgressMemoryStore,
    session_id: str,
    items: list[ContextItem],
    cfg: ProgressMemoryConfig,
    analyzer_factory,
    api_key: str | None = None,
) -> dict[str, Any]:
    _, telemetry = run_progress_memory(
        store=store,
        session_id=session_id,
        items=items,
        prompt_items=items,
        current_tokens=sum(tokens(i.content) for i in items),
        cfg=cfg,
        analyzer_factory=analyzer_factory,
        api_key=api_key,
    )
    return telemetry


def _capture_analyzer_factory(sink: dict[str, Any]):
    """Uses production ``LLMProgressAnalyzer.analyze`` (prompt build + parse path)."""

    class _StubProvider:
        def complete(self, prompt: str, api_key: str | None = None, json_mode: bool = False):
            sink["prompt_len"] = len(prompt)
            sink["prompt_hash"] = _prompt_digest(prompt)
            sink["credential_via_request"] = api_key is not None
            sink["_prompt"] = prompt
            port_id = f"u-{READINESS_PORT_TURN}"
            sink["port_id_in_prompt"] = f'"{port_id}"' in prompt
            body = '{"ops":[],"covered":[]}'
            return ProviderResult(
                body,
                tokens(prompt),
                tokens(body),
                total_tokens=tokens(prompt) + tokens(body),
            )

    def factory():
        analyzer = LLMProgressAnalyzer(_StubProvider(), json_mode=True)
        original = analyzer.analyze

        def analyze(existing, batch, api_key=None, complete_ids=frozenset()):  # noqa: ANN001
            sink["batch_ids"] = [i.id for i in batch]
            sink["batch_items"] = len(batch)
            sink["complete_ids_count"] = len(complete_ids)
            sink["existing_memory_entries"] = len(existing)
            return original(existing, batch, api_key, complete_ids)

        analyzer.analyze = analyze  # type: ignore[method-assign]
        return analyzer

    return factory


def _replay_controlled_turn38_capture(
    sink: dict[str, Any],
    *,
    cfg: ProgressMemoryConfig,
    session_id: str,
    api_key: str | None,
) -> dict[str, Any]:
    """Replay harness timing: PM on each user turn before the assistant stub exists."""
    store = ProgressMemoryStore()
    history: list[dict] = []
    telemetry: dict[str, Any] = {}
    factory = _capture_analyzer_factory(sink)

    def _skip_mark_seen(self, mem, fingerprints):  # noqa: ANN001
        return None

    def _skip_apply_ops(mem, ops, cfg, now):  # noqa: ANN001
        return dict(_EMPTY_APPLY_COUNTS)

    with (
        patch.object(ProgressMemoryStore, "mark_seen", _skip_mark_seen),
        patch.object(pm, "apply_ops", _skip_apply_ops),
    ):
        for turn in range(1, 38):
            items = _payload_items(history, turn)
            _invoke_pm(store, session_id, items, cfg, factory, api_key)
            history.append(_item(f"u-{turn}", "user", USER_TURNS[turn - 1].content, turn))
            history.append(
                _item(
                    f"a-{turn}",
                    "assistant",
                    CONTROLLED_ASSISTANT_STUB.format(n=turn),
                    turn,
                )
            )
        items38 = _payload_items(history, 38)
        sink["request_items"] = len(items38)
        sink["turn38_user_in_batch"] = any(i.id == "u-38" for i in items38)
        telemetry = _invoke_pm(store, session_id, items38, cfg, factory, api_key)
    return telemetry


def simplified_turn38_prompt_metadata() -> dict[str, Any]:
    """Legacy diagnostic: turn-37 window, default cfg, direct ``build_analyzer_prompt``."""
    cfg = ProgressMemoryConfig(enabled=True)
    items = history_items_through_turn(38, assistant_stub=CONTROLLED_ASSISTANT_STUB)
    new = [(pm._fingerprint(i), i) for i in items if i.role != "system"]
    batch = pm._select_batch(new, cfg, None)
    part = [i for _, i in batch]
    prompt = build_analyzer_prompt([], part, cfg.item_chars)
    port_id = f"u-{READINESS_PORT_TURN}"
    return {
        "path": "simplified_diagnostic",
        "config_source": "ProgressMemoryConfig(enabled=True) defaults",
        "includes_turn38_user": False,
        "request_items": len(items),
        "prompt_len": len(prompt),
        "prompt_hash": _prompt_digest(prompt),
        "batch_items": len(part),
        "complete_ids_count": 0,
        "port_id_in_batch": port_id in {i.id for i in part},
        "port_id_in_prompt": f'"{port_id}"' in prompt,
    }


def production_equivalent_turn38_prompt_metadata(
    api_key: str | None = None,
) -> dict[str, Any]:
    """Dry-run production ``run_progress_memory`` through controlled turn 38."""
    cfg = progress_memory_config()
    sink: dict[str, Any] = {}
    telemetry = _replay_controlled_turn38_capture(
        sink, cfg=cfg, session_id="pm-prod-equiv-dry", api_key=api_key
    )
    analysis = telemetry.get("analysis") or {}
    port_id = f"u-{READINESS_PORT_TURN}"
    sink.pop("_prompt", None)
    return {
        "path": "production_equivalent",
        "config_source": "progress_memory_config",
        "includes_turn38_user": True,
        "optimizer_applied": False,
        "analysis_attempted": bool(analysis.get("attempted")),
        "analysis_status": analysis.get("status"),
        "prompt_len": sink.get("prompt_len"),
        "prompt_hash": sink.get("prompt_hash"),
        "batch_items": sink.get("batch_items"),
        "batch_full_items": analysis.get("batch_full_items"),
        "complete_ids_count": sink.get("complete_ids_count"),
        "existing_memory_entries": sink.get("existing_memory_entries"),
        "port_id_in_batch": port_id in set(sink.get("batch_ids") or []),
        "port_id_in_prompt": sink.get("port_id_in_prompt"),
        "credential_via_request": sink.get("credential_via_request"),
        "request_items": sink.get("request_items"),
        "turn38_user_in_batch": "u-38" in set(sink.get("batch_ids") or []),
    }


def production_equivalent_turn38_live_gemini(
    api_key: str | None = None,
) -> dict[str, Any]:
    """One Gemini call on the production-built turn-38 prompt (no apply/mark_seen)."""
    cfg = progress_memory_config()
    sink: dict[str, Any] = {}
    telemetry = _replay_controlled_turn38_capture(
        sink, cfg=cfg, session_id="pm-prod-equiv-live", api_key=api_key
    )
    analysis = telemetry.get("analysis") or {}
    port_id = f"u-{READINESS_PORT_TURN}"
    prompt = sink.pop("_prompt", None)
    meta = {
        "path": "production_equivalent_live",
        "config_source": "progress_memory_config",
        "includes_turn38_user": True,
        "analysis_attempted": bool(analysis.get("attempted")),
        "analysis_status": analysis.get("status"),
        "prompt_len": sink.get("prompt_len"),
        "prompt_hash": sink.get("prompt_hash"),
        "batch_items": sink.get("batch_items"),
        "batch_full_items": analysis.get("batch_full_items"),
        "complete_ids_count": sink.get("complete_ids_count"),
        "port_id_in_batch": port_id in set(sink.get("batch_ids") or []),
        "port_id_in_prompt": sink.get("port_id_in_prompt"),
        "credential_via_request": sink.get("credential_via_request"),
        "request_items": sink.get("request_items"),
        "turn38_user_in_batch": "u-38" in set(sink.get("batch_ids") or []),
    }
    if not analysis.get("attempted") or not isinstance(prompt, str):
        meta["provider"] = "skipped"
        meta["reason"] = "analyzer_not_called"
        return meta
    try:
        reply = analyzer_llm_provider(settings()).complete(
            prompt, api_key=api_key, json_mode=True
        )
    except ProviderFailure as error:
        meta["provider"] = "failed"
        meta["category"] = error.category
        return meta
    classified = classify_analyzer_text(reply.text, set(sink.get("batch_ids") or []))
    meta.update(classified)
    meta["provider"] = "success"
    meta["output_tokens"] = reply.output_tokens
    meta.pop("mentions_distinct_port", None)
    return meta


def history_items_through_turn(turn_n: int, *, assistant_stub: str) -> list[ContextItem]:
    """Build optimizer window items for scenario v2 through ``turn_n`` (exclusive probe)."""
    history: list[dict] = []
    for n in range(1, turn_n):
        history.append(_item(f"u-{n}", "user", USER_TURNS[n - 1].content, n))
        history.append(_item(f"a-{n}", "assistant", assistant_stub.format(n=n), n))
    payload = build_items(history, _item(f"u-{turn_n}", "user", "probe", turn_n))
    return [ContextItem.model_validate(i) for i in payload[:-1]]


def analyzer_batch_ids_at_turn(
    turn_n: int,
    *,
    cfg: ProgressMemoryConfig | None = None,
    assistant_stub: str = "Acknowledged turn {n}.",
) -> frozenset[str]:
    cfg = cfg or ProgressMemoryConfig(enabled=True)
    items = history_items_through_turn(turn_n, assistant_stub=assistant_stub)
    new = [(pm._fingerprint(i), i) for i in items if i.role != "system"]
    batch = pm._select_batch(new, cfg, None)
    return frozenset(i.id for _, i in batch)


def item_in_window(turn_n: int, item_id: str) -> bool:
    items = history_items_through_turn(turn_n, assistant_stub="Acknowledged turn {n}.")
    return any(i.id == item_id for i in items)


def simulate_first_analyzer_at_turn38_empty_ops(
    *,
    cfg: ProgressMemoryConfig | None = None,
    session_id: str = "pm-diagnostic",
) -> dict[str, Any]:
    """Replay turns 1–38 with production cfg; empty analyzer JSON each time analyzer runs."""
    cfg = cfg or replace(progress_memory_config(), compaction=True)
    store = ProgressMemoryStore()
    items: list = []
    telemetry: dict[str, Any] = {}
    stub = "Acknowledged turn {n}."
    for n in range(1, 39):
        items.append(item(f"u-{n}", "user", USER_TURNS[n - 1].content, n))
        items.append(item(f"a-{n}", "assistant", stub.format(n=n), n))
        _, telemetry = run(
            store,
            items,
            ScriptedProvider(lambda _p: {"ops": []}),
            cfg=cfg,
            sid=session_id,
        )
    analysis = telemetry["analysis"]
    port_id = f"u-{READINESS_PORT_TURN}"
    port_item = next(i for i in items if i.id == port_id)
    port_fp = pm._fingerprint(port_item)
    mem = store.session(session_id)
    obs = pm_analysis_observability(analysis)
    return {
        "analysis_status": analysis.get("status"),
        "batch_items": analysis.get("batch_items"),
        "parse_rejected": analysis.get("rejected"),
        "observability": obs,
        "memory_entry_count": len(mem.entries),
        "port_id": port_id,
        "port_in_batch": port_id in analyzer_batch_ids_at_turn(38, cfg=cfg),
        "port_fingerprint_seen": port_fp in mem.seen,
        "port_in_memory": any("9443" in (e.current or "") for e in mem.entries.values()),
    }


def deterministic_fact_chain(distinct_port: str = "19437") -> dict[str, Any]:
    """Prove parser/apply/retrieve/inject work when the analyzer proposes a valid op."""
    cfg = replace(
        progress_memory_config(),
        compaction=False,
        window_items=6,
        maintain_ratio=0.0,
        min_new_tokens=0,
        force_new_tokens=0,
        recent_items=0,
    )
    source = (
        f"For the API deployment readinessProbe, document path /ready on port {distinct_port} "
        "in the Helm values and keep graceful shutdown unchanged."
    )
    items = [
        item("u0", "user", "Neutral layout work.", 0),
        item("u-fact", "user", source, 1),
    ]
    script = {
        "u-fact": {
            "ops": [
                op(
                    "CREATE",
                    "readiness-probe",
                    f"readinessProbe path /ready on port {distinct_port}",
                    ids=("u-fact",),
                    status="implemented",
                )
            ],
            "covered": [],
        }
    }

    def provider(prompt: str):
        for key, payload in script.items():
            if key in prompt:
                return payload
        return {"ops": []}

    store = ProgressMemoryStore()
    run(store, items, ScriptedProvider(provider), cfg=cfg, sid="chain")
    for n in range(2, 12):
        items.append(item(f"u{n}", "user", f"Filler topic {n} without durable decisions.", n))
        items.append(item(f"a{n}", "assistant", "Acknowledged.", n))
    query = [
        item(
            "u-q",
            "user",
            f"What exact port number did we document for the readinessProbe? Reply with the number only.",
            12,
        )
    ]
    visible = [i for i in items if i.id != "u-fact"]
    out, t = run(
        store,
        items + query,
        ScriptedProvider(lambda _p: {"ops": []}),
        cfg=cfg,
        sid="chain",
        prompt_items=visible + query,
    )
    injected = t["retrieval"]["injected_text"]
    sys_items = [i for i in out if i.role == "system"]
    return {
        "distinct_port": distinct_port,
        "stored": distinct_port in next(iter(store.session("chain").entries.values())).current,
        "injected": distinct_port in injected,
        "system_prompt_contains_fact": bool(sys_items) and distinct_port in sys_items[0].content,
        "fact_absent_from_window": distinct_port not in "\n".join(
            i.content for i in out if i.id != "u-q" and not i.id.startswith("progress")
        ),
    }


def classify_analyzer_text(text: str, valid_ids: set[str]) -> dict[str, Any]:
    """Bounded classification of analyzer output (no raw text returned)."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    try:
        ops, rejected = parse_ops(text, valid_ids)
    except (ValueError, TypeError, KeyError):
        return {
            "class": "malformed",
            "response_len": len(text),
            "response_fingerprint": digest,
            "parse_rejected": None,
            "accepted_ops": 0,
        }
    obs = pm_analysis_observability(
        {
            "attempted": True,
            "status": "applied",
            "rejected": rejected,
            "ops": {
                "CREATE": sum(1 for o in ops if o.op == "CREATE"),
                "UPDATE": sum(1 for o in ops if o.op == "UPDATE"),
                "INVALIDATE": sum(1 for o in ops if o.op == "INVALIDATE"),
            },
            "op_log": [{"op": o.op, "key": o.key, "evidence": list(o.evidence)} for o in ops],
        }
    )
    if not ops and rejected == 0:
        clazz = "valid_empty"
    elif not ops and rejected > 0:
        clazz = "rows_rejected"
    else:
        clazz = "accepted_ops"
    return {
        "class": clazz,
        "response_len": len(text),
        "response_fingerprint": digest,
        "parse_rejected": rejected,
        "accepted_ops": len(ops),
        "pm_outcome": obs["pm_outcome"],
        "mentions_distinct_port": bool(re.search(r"\b19437\b", text)),
    }


def live_turn38_analyzer_classification() -> dict[str, Any]:
    """One production-path Gemini call on the turn-38 batch prompt (optional)."""
    cfg = ProgressMemoryConfig(enabled=True)
    items = history_items_through_turn(38, assistant_stub="Acknowledged turn {n}.")
    new = [(pm._fingerprint(i), i) for i in items if i.role != "system"]
    batch = pm._select_batch(new, cfg, None)
    part = [i for _, i in batch]
    valid_ids = {i.id for i in part}
    prompt = build_analyzer_prompt([], part, cfg.item_chars)
    port_id = f"u-{READINESS_PORT_TURN}"
    try:
        reply = analyzer_llm_provider(settings()).complete(prompt, json_mode=True)
    except ProviderFailure as error:
        return {"provider": "failed", "category": error.category}
    classified = classify_analyzer_text(reply.text, valid_ids)
    classified.update(
        {
            "provider": "success",
            "output_tokens": reply.output_tokens,
            "batch_items": len(part),
            "port_id_in_batch": port_id in valid_ids,
            "port_id_in_prompt": port_id in prompt,
        }
    )
    return classified
