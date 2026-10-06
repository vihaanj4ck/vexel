"""Atomic JSON checkpoints for product-validation runs (eval-only)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_memora_context_management_system.backend.eval.product_validation.scenario import (
    SCENARIO_ID,
    SCENARIO_VERSION,
    scenario_digest,
)
from build_memora_context_management_system.backend.eval.product_validation.telemetry import (
    TurnTelemetry,
    aggregate_turns,
)

CHECKPOINT_SCHEMA = 1


class CheckpointError(ValueError):
    """Checkpoint cannot be loaded or resumed. Existing file is left unchanged."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write via a temp file in the same directory, then replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = json.dumps(payload, indent=2).encode("utf-8")
    with tmp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def arm_name(progress_memory_enabled: bool) -> str:
    return "PM_ON" if progress_memory_enabled else "PM_OFF"


def new_checkpoint(
    *,
    validation_run_id: str,
    progress_memory_enabled: bool,
    provider: str,
    main_model: str | None,
    comparison_enabled: bool,
    planned_turns: int,
    session_id: str,
    session_token: str,
) -> dict[str, Any]:
    now = utc_now()
    return {
        "schema_version": CHECKPOINT_SCHEMA,
        "scenario_id": SCENARIO_ID,
        "scenario_version": SCENARIO_VERSION,
        "scenario_digest": scenario_digest(),
        "validation_run_id": validation_run_id,
        "arm": arm_name(progress_memory_enabled),
        "progress_memory_enabled": progress_memory_enabled,
        "provider": provider,
        "main_model": main_model,
        "comparison_enabled": comparison_enabled,
        "planned_turns": planned_turns,
        "completed_turn": 0,
        "session_id": session_id,
        "session_token": session_token,
        "history": [],
        "turns": [],
        "recovery_answers": {},
        "errors": [],
        "session_replacements": [],
        "created_at": now,
        "updated_at": now,
    }


def load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"corrupt checkpoint {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise CheckpointError(f"corrupt checkpoint {path}: root must be an object")
    validate_checkpoint(data)
    return data


def validate_checkpoint(data: dict[str, Any]) -> None:
    version = data.get("schema_version")
    if version != CHECKPOINT_SCHEMA:
        raise CheckpointError(
            f"incompatible checkpoint schema {version!r}; expected {CHECKPOINT_SCHEMA}"
        )
    if data.get("scenario_id") != SCENARIO_ID:
        raise CheckpointError(
            f"incompatible scenario_id {data.get('scenario_id')!r}; expected {SCENARIO_ID}"
        )
    if data.get("scenario_version") != SCENARIO_VERSION:
        raise CheckpointError(
            f"incompatible scenario_version {data.get('scenario_version')!r}; "
            f"expected {SCENARIO_VERSION}"
        )
    if data.get("scenario_digest") != scenario_digest():
        raise CheckpointError(
            "incompatible scenario_digest; prompts changed since this checkpoint was written"
        )
    if data.get("arm") not in ("PM_OFF", "PM_ON"):
        raise CheckpointError(f"incompatible arm {data.get('arm')!r}")
    if data.get("arm") != arm_name(bool(data.get("progress_memory_enabled"))):
        raise CheckpointError("arm does not match progress_memory_enabled")
    completed = data.get("completed_turn")
    turns = data.get("turns")
    if not isinstance(completed, int) or completed < 0:
        raise CheckpointError("completed_turn is missing or invalid")
    if not isinstance(turns, list) or len(turns) != completed:
        raise CheckpointError(
            f"turns length {len(turns) if isinstance(turns, list) else 'invalid'} "
            f"!= completed_turn {completed}"
        )
    for index, row in enumerate(turns, start=1):
        if not isinstance(row, dict) or row.get("turn") != index:
            raise CheckpointError(f"turn {index} is missing or out of order")
    history = data.get("history")
    if not isinstance(history, list):
        raise CheckpointError("history must be a list")


def assert_resume_config(data: dict[str, Any], *, provider: str, main_model: str | None) -> None:
    if data.get("provider") != provider or data.get("main_model") != main_model:
        raise CheckpointError(
            f"provider/model mismatch: checkpoint has {data.get('provider')}/{data.get('main_model')}, "
            f"resume requested {provider}/{main_model}"
        )


def commit_turn(data: dict[str, Any], row: dict[str, Any], history: list[dict[str, Any]]) -> None:
    """Append one finished turn. Caller persists with atomic_write_json."""
    expected = int(data["completed_turn"]) + 1
    if row.get("turn") != expected:
        raise CheckpointError(
            f"refusing to record turn {row.get('turn')}; next turn is {expected}"
        )
    data["turns"].append(row)
    data["completed_turn"] = expected
    data["history"] = history
    data["updated_at"] = utc_now()


def turns_from_checkpoint(data: dict[str, Any]) -> list[TurnTelemetry]:
    rows = []
    for raw in data["turns"]:
        keys = TurnTelemetry.__dataclass_fields__.keys()
        rows.append(TurnTelemetry(**{k: raw[k] for k in keys if k in raw}))
    return rows


def format_progress(data: dict[str, Any]) -> str:
    rows = turns_from_checkpoint(data)
    totals = aggregate_turns(rows)
    lines = [
        f"{data['arm']}",
        f"Turn {data['completed_turn']} / {data['planned_turns']}",
        f"session_id: {data['session_id']}",
        f"Main input tokens: {totals.main_input_tokens}",
        f"Main output tokens: {totals.main_output_tokens}",
        f"Optimizer saved: {totals.main_context_input_saved}",
        f"Optimizer analyzer tokens: {totals.optimizer_analyzer_tokens}",
        f"PM analyzer tokens: {totals.pm_analyzer_tokens}",
        f"PM analyzer calls: {totals.pm_analyzer_calls}",
        f"PM injections: {totals.pm_injections}",
        f"Errors: {len(data.get('errors') or [])}",
    ]
    if data.get("session_replacements"):
        lines.append(
            "Session rebound: "
            + ", ".join(
                f"{row['from_session_id']} -> {row['to_session_id']} at turn {row['at_turn']}"
                for row in data["session_replacements"]
            )
        )
        if data["arm"] == "PM_ON":
            lines.append(
                "Progress Memory held by the previous API process was not restored."
            )
    return "\n".join(lines)
