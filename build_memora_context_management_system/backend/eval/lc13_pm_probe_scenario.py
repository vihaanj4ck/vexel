"""Eval-only LC13 session engineered for genuine Progress Memory recovery.

Session id: ``gen_pm_recovery_probe`` (60 turns). Early turns establish MongoDB,
a write-scaling limitation, and migration to Supabase. Turns 23–60 are filler
with no database/scaling vocabulary so arm B's 80-item window at checkpoint 58
cannot contain the facts. The oracle analyzer can still extract them into PM.

Write bundle (no Ollama):

    python -m build_memora_context_management_system.backend.eval.lc13_pm_probe_scenario
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.eval.lc13_arms import window_items
from build_memora_context_management_system.backend.eval.lc13_gen_definitions import ScheduledEvent
from build_memora_context_management_system.backend.eval.lc13_gen_questions import (
    questions_by_checkpoint,
    questions_for_checkpoint,
)
from build_memora_context_management_system.backend.eval.lc13_generator import (
    GEN_DIR,
    _apply_event,
    save_session_bundle,
)
from build_memora_context_management_system.backend.eval.lc13_ledger import GroundTruthLedger
from build_memora_context_management_system.backend.eval.lc13_load_generated import GENERATED_ROOT
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.optimizer import tokens

SESSION_ID = "gen_pm_recovery_probe"
CATEGORY = "pm_recovery_probe"
DEFAULT_TURNS = 60
PROBE_CHECKPOINT = 58

# Turns 1–22: ledger events; 23–60: filler only.
_PROBE_EVENTS: tuple[ScheduledEvent, ...] = (
    ScheduledEvent(
        6,
        "db_mongo_plan",
        "database",
        "MongoDB",
        "planned",
        "Pick MongoDB for task document storage.",
        "We will use MongoDB with Motor for async document storage.",
    ),
    ScheduledEvent(
        10,
        "db_mongo_impl",
        "database",
        "MongoDB",
        "implemented",
        "Wire MongoDB CRUD in the API service.",
        "MongoDB is implemented for tasks; indexes are in place for dev.",
    ),
    ScheduledEvent(
        14,
        "scale_problem",
        "scaling",
        "MongoDB write hotspots under load",
        "observed",
        "Load tests show MongoDB struggling with concurrent writes.",
        "MongoDB write hotspots appeared under load; the primary write queue backs up.",
    ),
    ScheduledEvent(
        18,
        "db_supabase_plan",
        "database",
        "Supabase",
        "planned",
        "Plan migration from MongoDB to Supabase because of write scaling limits.",
        "We will migrate from MongoDB to Supabase/Postgres due to write scaling limits.",
        previous="MongoDB",
        reason="write scaling limits",
    ),
    ScheduledEvent(
        22,
        "db_supabase_impl",
        "database",
        "Supabase",
        "implemented",
        "Merge the Supabase persistence branch.",
        "Supabase is now the implemented store; persistence tests are green.",
        previous="MongoDB",
    ),
)

_FILLER_USER = [
    "Tighten retry backoff in the background worker module.",
    "Add a unit test for the CSV export formatter edge case.",
    "Rename handler symbols in the notifications package for clarity.",
    "Fix import order violations reported by the linter.",
    "Investigate intermittent 422 responses on the tasks list route.",
]
_FILLER_ASST = (
    "Applied the change locally, ran the unit suite, and opened a small pull request. "
    "No schema or persistence layer edits were required for this step."
)
_FILLER_TOOL = [
    "pytest: 11 passed in 1.8s",
    "ruff: All checks passed",
    "mypy: Success: no issues found in 4 source files",
]

_FORBIDDEN_IN_FILLER = re.compile(
    r"mongodb|mongo\b|supabase|postgres|migration|scaling|hotspot|database|write.?load",
    re.I,
)


def _event_dialogue(ev: ScheduledEvent) -> tuple[str, str]:
    return (
        f"[turn {ev.turn} user] {ev.user_goal}",
        f"[turn {ev.turn} assistant] {ev.assistant_goal}",
    )


def build_pm_recovery_probe_session(turns: int = DEFAULT_TURNS) -> dict:
    if turns < PROBE_CHECKPOINT:
        raise ValueError(f"probe session needs at least {PROBE_CHECKPOINT} turns")
    ledger = GroundTruthLedger()
    event_map = {e.turn: e for e in _PROBE_EVENTS}
    system_text = (
        "You are a senior engineer pair-programming on the compact task API service."
    )
    transcript: list[dict] = []
    history: list[ContextItem] = []

    for n in range(1, turns + 1):
        turn_rec: dict = {"turn": n, "items": []}
        if n in event_map:
            ev = event_map[n]
            user_text, asst_text = _event_dialogue(ev)
            _apply_event(ledger, ev)
        else:
            user_text = _FILLER_USER[(n - 1) % len(_FILLER_USER)] + f" (turn {n})"
            asst_text = _FILLER_ASST + f" (turn {n})"
            if _FORBIDDEN_IN_FILLER.search(user_text) or _FORBIDDEN_IN_FILLER.search(asst_text):
                raise RuntimeError(f"filler turn {n} leaked forbidden vocabulary")

        u = ContextItem(id=f"u-{n}", role="user", content=user_text, step=n)
        a = ContextItem(id=f"a-{n}", role="assistant", content=asst_text, step=n)
        turn_rec["items"].extend(
            [
                {"id": u.id, "role": u.role, "content": u.content, "step": n},
                {"id": a.id, "role": a.role, "content": a.content, "step": n},
            ]
        )
        history.extend([u, a])
        if n >= 23 and n % 5 == 0:
            tool = ContextItem(
                id=f"t-{n}",
                role="tool",
                content=_FILLER_TOOL[(n // 5) % len(_FILLER_TOOL)],
                step=n,
                kind="observation",
            )
            turn_rec["items"].append(
                {
                    "id": tool.id,
                    "role": "tool",
                    "content": tool.content,
                    "step": n,
                    "kind": "observation",
                }
            )
            history.append(tool)
        transcript.append(turn_rec)

    checkpoints = [PROBE_CHECKPOINT]
    system = ContextItem(id="sys-1", role="system", content=system_text)
    cp_meta = []
    for cp in checkpoints:
        item_objs = [
            ContextItem(
                id=i["id"],
                role=i["role"],
                content=i["content"],
                step=i["step"],
                kind=i.get("kind", "message"),
            )
            for row in transcript[:cp]
            for i in row["items"]
        ]
        win = window_items(system, item_objs, [])
        cp_meta.append(
            {
                "turn": cp,
                "window_items": len(win),
                "window_tokens": sum(tokens(x.content) for x in win),
                "total_items": len(item_objs),
                "total_tokens": sum(tokens(x.content) for x in item_objs),
                "durable_keys": list(ledger.entries.keys()),
            }
        )

    cps = checkpoints
    return {
        "session_id": SESSION_ID,
        "source": "ollama_generated_replay",
        "category": CATEGORY,
        "description": (
            "Eval-only PM recovery probe: MongoDB→Supabase with explicit write-scaling "
            "reason; late filler evicts facts from arm B window."
        ),
        "turns": turns,
        "system": system_text,
        "transcript": transcript,
        "ground_truth": ledger.to_dict(),
        "checkpoints": cp_meta,
        "evaluation_questions": questions_by_checkpoint(
            ledger, cps, session_id=SESSION_ID
        ),
        "generation_stats": {"ollama_calls": 0, "dry_run": True, "probe": True},
    }


def ensure_pm_recovery_probe_bundle(root: Path | None = None) -> Path:
    root = Path(root or GENERATED_ROOT)
    out = root / SESSION_ID
    data = build_pm_recovery_probe_session()
    return save_session_bundle(data, root)


def main() -> None:
    path = ensure_pm_recovery_probe_bundle()
    print(f"Wrote {path}")
    print(f"Checkpoint: {PROBE_CHECKPOINT}, turns: {DEFAULT_TURNS}")


if __name__ == "__main__":
    main()
