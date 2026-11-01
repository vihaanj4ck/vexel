"""Replay conversation through production chat API (frontend-shaped requests)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from build_memora_context_management_system.backend.eval.product_validation.checkpoint import (
    atomic_write_json,
    commit_turn,
    new_checkpoint,
    turns_from_checkpoint,
)
from build_memora_context_management_system.backend.eval.product_validation.grading import (
    visible_facts,
)
from build_memora_context_management_system.backend.eval.product_validation.scenario import (
    SCENARIO_LABEL,
    UserTurn,
)
from build_memora_context_management_system.backend.eval.product_validation.telemetry import (
    TurnTelemetry,
    aggregate_turns,
    turn_from_response,
)

MAX_ITEMS = 80
MAX_ITEM_CHARS = 12000


class ChatTransport(Protocol):
    def create_session(self, label: str) -> tuple[str, str]: ...

    def chat(
        self,
        session_id: str,
        session_token: str,
        items: list[dict[str, Any]],
    ) -> dict[str, Any]: ...

    def session_alive(self, session_id: str, session_token: str) -> bool: ...


@dataclass
class RunConfig:
    progress_memory_enabled: bool
    comparison_enabled: bool = False
    optimize: bool = True
    use_analyzer: bool = True
    provider: str = "ollama"
    main_model: str | None = "gpt-oss:20b"
    # Controlled eval: replace model answers with neutral stubs (no recovery leakage).
    neutral_assistant_replies: bool = False


@dataclass
class ConversationRun:
    config: RunConfig
    session_id: str
    turns: list[TurnTelemetry] = field(default_factory=list)
    recovery_answers: dict[str, str | None] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def totals(self):
        return aggregate_turns(self.turns)

    def to_dict(self) -> dict[str, Any]:
        return {
            "progress_memory_enabled": self.config.progress_memory_enabled,
            "session_id": self.session_id,
            "turns": [t.to_dict() for t in self.turns],
            "recovery_answers": self.recovery_answers,
            "totals": self.totals().to_dict(),
            "errors": self.errors,
        }


def _item(
    item_id: str,
    role: str,
    content: str,
    step: int,
    kind: str = "message",
) -> dict[str, Any]:
    return {
        "id": item_id,
        "role": role,
        "content": content[:MAX_ITEM_CHARS],
        "step": step,
        "kind": kind,
    }


def build_items(history: list[dict[str, Any]], user: dict[str, Any]) -> list[dict[str, Any]]:
    """Mirror ``useMemoraChat``: newest user turn + trimmed history (max 80 items)."""
    fresh = [user]
    room = MAX_ITEMS - len(fresh)
    trimmed = history[-max(room, 0) :] if room > 0 else []
    return [*trimmed, *fresh]


def _run_from_checkpoint(config: RunConfig, checkpoint: dict[str, Any]) -> ConversationRun:
    run = ConversationRun(config=config, session_id=checkpoint["session_id"])
    run.turns = turns_from_checkpoint(checkpoint)
    run.recovery_answers = dict(checkpoint.get("recovery_answers") or {})
    run.errors = list(checkpoint.get("errors") or [])
    return run


def replay_conversation(
    transport: ChatTransport,
    user_turns: tuple[UserTurn, ...],
    config: RunConfig,
    *,
    on_turn: Callable[[int, int], None] | None = None,
    checkpoint: dict[str, Any] | None = None,
    checkpoint_path: Any | None = None,
    validation_run_id: str | None = None,
) -> ConversationRun:
    """Replay user turns. When ``checkpoint_path`` is set, persist after each turn.

    A turn is durable only after ``atomic_write_json`` returns. A kill during the
    LLM call leaves that turn uncommitted, so resume retries it once. A caught
    error (including timeout) is committed and is not retried.
    """
    from pathlib import Path

    path = Path(checkpoint_path) if checkpoint_path is not None else None
    if checkpoint is None:
        session_id, token = transport.create_session(
            f"{SCENARIO_LABEL} (PM={'on' if config.progress_memory_enabled else 'off'})"
        )
        if path is not None:
            checkpoint = new_checkpoint(
                validation_run_id=validation_run_id or session_id,
                progress_memory_enabled=config.progress_memory_enabled,
                provider=config.provider,
                main_model=config.main_model,
                comparison_enabled=config.comparison_enabled,
                planned_turns=len(user_turns),
                session_id=session_id,
                session_token=token,
            )
            atomic_write_json(path, checkpoint)
    else:
        session_id = checkpoint["session_id"]
        token = checkpoint["session_token"]
        if not transport.session_alive(session_id, token):
            new_id, new_token = transport.create_session(
                f"{SCENARIO_LABEL} (PM={'on' if config.progress_memory_enabled else 'off'}) resume"
            )
            checkpoint["session_replacements"].append(
                {
                    "from_session_id": session_id,
                    "to_session_id": new_id,
                    "at_turn": int(checkpoint["completed_turn"]) + 1,
                    "reason": "previous API session was not alive; same arm only",
                }
            )
            checkpoint["session_id"] = new_id
            checkpoint["session_token"] = new_token
            session_id, token = new_id, new_token
            if path is not None:
                atomic_write_json(path, checkpoint)

    assert checkpoint is not None or path is None
    run = (
        _run_from_checkpoint(config, checkpoint)
        if checkpoint is not None and checkpoint["completed_turn"]
        else ConversationRun(config=config, session_id=session_id)
    )
    run.session_id = session_id
    history: list[dict[str, Any]] = list(checkpoint["history"]) if checkpoint else []
    start = int(checkpoint["completed_turn"]) + 1 if checkpoint else 1

    for n, turn in enumerate(user_turns, start=1):
        if n < start:
            continue
        if on_turn:
            on_turn(n, len(user_turns))
        user_item = _item(f"u-{n}", "user", turn.content, n)
        payload_items = build_items(history, user_item)
        started = time.perf_counter()
        error = None
        body: dict[str, Any] = {}
        try:
            body = transport.chat(session_id, token, payload_items)
        except Exception as exc:  # noqa: BLE001 — harness must continue
            error = f"{type(exc).__name__}: {exc}"
            run.errors.append(f"turn {n}: {error}")
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        row = turn_from_response(
            n,
            user_item["id"],
            turn.recovery_id,
            body,
            elapsed_ms=elapsed_ms,
            error=error,
        )
        if turn.recovery_id:
            row.visible_facts = visible_facts(
                [str(i.get("content") or "") for i in payload_items[:-1]]
            )
        run.turns.append(row)

        answer = body.get("answer")
        history.append(user_item)
        if config.neutral_assistant_replies and not turn.recovery_id:
            answer = f"Acknowledged turn {n}."
        if isinstance(answer, str) and answer.strip():
            history.append(_item(f"a-{n}", "assistant", answer.strip(), n))
            if turn.recovery_id:
                run.recovery_answers[turn.recovery_id] = answer.strip()
        elif turn.recovery_id:
            run.recovery_answers[turn.recovery_id] = None

        if checkpoint is not None and path is not None:
            checkpoint["recovery_answers"] = dict(run.recovery_answers)
            checkpoint["errors"] = list(run.errors)
            commit_turn(checkpoint, row.to_dict(), history)
            atomic_write_json(path, checkpoint)

    return run
