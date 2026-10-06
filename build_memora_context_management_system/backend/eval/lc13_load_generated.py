"""Discover and load Ollama-generated sessions into LC13 ``Scenario`` objects.

On-disk contract (written by ``lc13_generator.save_session_bundle``)::

    <root>/<session_id>/session.json   {"session_id", "source", "category",
                                        "description", "turns": <int>,
                                        "system", "transcript": [{"turn", "items"}],
                                        "ground_truth", "checkpoints", ...,
                                        "status": "complete"}
    <root>/<session_id>/transcript.json  same list as session["transcript"]
    <root>/<session_id>/ground_truth.json

``session["turns"]`` is an integer; the conversation is ``session["transcript"]``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from build_memora_context_management_system.backend.eval.lc13_checkpoints import (
    harness_extra_checkpoints,
)
from build_memora_context_management_system.backend.eval.lc13_gen_definitions import (
    default_checkpoints,
)
from build_memora_context_management_system.backend.eval.lc13_gen_questions import (
    questions_for_checkpoint,
)
from build_memora_context_management_system.backend.eval.lc13_ledger import GroundTruthLedger
from build_memora_context_management_system.backend.eval.lc13_scenarios import (
    Scenario,
    TurnEvent,
)
from build_memora_context_management_system.backend.models import ContextItem

GENERATED_SOURCE = "ollama_generated_replay"
GENERATED_ROOT = Path(os.environ.get("TEMP", ".")) / "memora_lc13_generated"


class GeneratedSessionError(ValueError):
    """A generated artifact is missing, incomplete, or malformed."""


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise GeneratedSessionError(f"missing {path}") from None
    except json.JSONDecodeError as exc:
        raise GeneratedSessionError(f"invalid JSON in {path}: {exc}") from None


def load_transcript(path: Path) -> list[dict]:
    """Turn rows, ordered by turn. ``session.json`` wins; ``transcript.json`` is the fallback."""
    session = _read_json(path / "session.json")
    rows = session.get("transcript")
    if not isinstance(rows, list) or not rows:
        rows = _read_json(path / "transcript.json")
    if not isinstance(rows, list) or not rows:
        raise GeneratedSessionError(f"no transcript in {path}")
    for row in rows:
        if not isinstance(row, dict) or "turn" not in row or "items" not in row:
            raise GeneratedSessionError(f"malformed transcript row in {path}")
    return sorted(rows, key=lambda r: int(r["turn"]))


def _turn_count(session: dict, rows: list[dict]) -> int:
    turns = session.get("turns")
    if isinstance(turns, list):  # tolerate a list of turns; the real file stores an int
        turns = len(turns)
    if not isinstance(turns, int) or isinstance(turns, bool) or turns < 1:
        turns = len(rows)
    return turns


def _checkpoints(session: dict, turns: int) -> list[int]:
    """Stored checkpoints plus harness-only extras (see ``lc13_checkpoints``).

    We do **not** append the final transcript turn by default: late turns occur
    after the PM analyzer call budget is often exhausted. Auth and PM-recovery
    probes use explicit harness checkpoint turns instead.
    """
    stored: list[int] = []
    for cp in session.get("checkpoints") or []:
        value = cp.get("turn") if isinstance(cp, dict) else cp
        if isinstance(value, int) and 0 < value <= turns:
            stored.append(value)
    cps = list(stored or default_checkpoints(turns))
    sid = session.get("session_id") or ""
    for extra in harness_extra_checkpoints(turns, sid):
        if extra not in cps:
            cps.append(extra)
    return sorted({c for c in cps if 0 < c <= turns})


def load_ledger(path: Path) -> GroundTruthLedger:
    return GroundTruthLedger.from_dict(_read_json(path / "ground_truth.json"))


def scenario_from_generated_dir(path: Path) -> Scenario:
    path = Path(path)
    session = _read_json(path / "session.json")
    rows = load_transcript(path)
    ledger = load_ledger(path)
    turns = _turn_count(session, rows)
    checkpoints = _checkpoints(session, turns)

    events: dict[int, tuple[str, str, list[TurnEvent]]] = {}
    for row in rows:
        n = int(row["turn"])
        texts = {
            i["role"]: i["content"]
            for i in row["items"]
            if i.get("role") in ("user", "assistant")
        }
        turn_events = [
            TurnEvent(
                op="UPDATE" if ev.get("key") in ledger.entries else "CREATE",
                key=ev["key"],
                current=ev.get("value"),
                transition=ev.get("reason"),
                status=ev.get("status", "planned"),
            )
            for ev in ledger.event_log
            if ev.get("turn") == n
        ]
        events[n] = (texts.get("user", ""), texts.get("assistant", ""), turn_events)

    return Scenario(
        id=session["session_id"],
        category=session.get("category", "generated"),
        description=session.get("description", ""),
        source=GENERATED_SOURCE,
        turns=turns,
        system=session["system"],
        events=events,
        checkpoints=checkpoints,
        questions={
            cp: questions_for_checkpoint(ledger, cp, session_id=session["session_id"])
            for cp in checkpoints
        },
        noise_seed=0,
        artifact_dir=str(path),
    )


def question_provenance(path: Path, sc: Scenario) -> dict:
    """Stored ``evaluation_questions.json`` vs the questions actually evaluated.

    Questions are re-derived from the ground-truth ledger as of each checkpoint, so
    an artifact written by an older generator may list different ids. Report it.
    """
    eq_path = Path(path) / "evaluation_questions.json"
    stored = _read_json(eq_path) if eq_path.is_file() else {}
    report = {}
    for cp, specs in sc.questions.items():
        stored_ids = [q["id"] for q in stored.get(str(cp), [])]
        resolved = [q.id for q in specs]
        report[str(cp)] = {
            "resolved_ids": resolved,
            "stored_ids": stored_ids,
            "matches_stored": stored_ids == resolved if stored_ids else None,
        }
    return {"source": "recomputed_from_ground_truth_as_of_checkpoint", "checkpoints": report}


def build_turns_from_generated(
    sc: Scenario, path: Path | None = None
) -> list[tuple[ContextItem, ContextItem, ContextItem | None]]:
    """(user, assistant, optional tool) per turn, in order, from the same source as the scenario."""
    path = Path(path or sc.artifact_dir or "")
    out: list[tuple[ContextItem, ContextItem, ContextItem | None]] = []
    for row in load_transcript(path):
        n = int(row["turn"])
        user = assistant = tool = None
        for item in row["items"]:
            role = item.get("role")
            if role == "user":
                user = ContextItem(id=item["id"], role="user", content=item["content"], step=n)
            elif role == "assistant":
                assistant = ContextItem(
                    id=item["id"], role="assistant", content=item["content"], step=n
                )
            elif role == "tool":
                tool = ContextItem(
                    id=item["id"],
                    role="tool",
                    content=item["content"],
                    step=n,
                    kind=item.get("kind", "observation"),
                )
        if user and assistant:
            out.append((user, assistant, tool))
    return out


def list_generated_sessions(root: Path, *, skipped: list[dict] | None = None) -> list[Path]:
    """Complete generated sessions under ``root``, sorted by id.

    Incomplete/invalid directories are skipped (and described in ``skipped`` if given)
    so one broken artifact never hides the rest.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    found: list[Path] = []
    for p in sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: d.name):
        if not (p / "session.json").is_file():
            continue
        try:
            session = _read_json(p / "session.json")
        except GeneratedSessionError as exc:
            if skipped is not None:
                skipped.append({"path": str(p), "reason": str(exc)})
            continue
        status = session.get("status", "complete")
        if status != "complete":
            if skipped is not None:
                skipped.append({"path": str(p), "reason": f"status={status}"})
            continue
        if session.get("source", GENERATED_SOURCE) != GENERATED_SOURCE:
            if skipped is not None:
                skipped.append({"path": str(p), "reason": f"source={session.get('source')}"})
            continue
        found.append(p)
    return found


def select_generated_sessions(
    root: Path,
    *,
    session_id: str | None = None,
    max_sessions: int | None = None,
) -> list[Path]:
    """Exactly the sessions requested, or raise: never fall back to another source."""
    available = list_generated_sessions(root)
    if not available:
        raise GeneratedSessionError(f"no complete generated sessions under {root}")
    if session_id:
        chosen = [p for p in available if p.name == session_id]
        if not chosen:
            names = ", ".join(p.name for p in available)
            raise GeneratedSessionError(
                f"generated session {session_id!r} not found under {root} (available: {names})"
            )
        available = chosen
    if max_sessions is not None:
        if max_sessions < 1:
            raise GeneratedSessionError("--max-sessions must be >= 1")
        available = available[:max_sessions]
    return available
