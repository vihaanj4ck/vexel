"""LC13 evaluation checkpoint policy (harness-only).

Does not change generated ``session.json`` artifacts. The loader merges these
turns into the scenario checkpoint list so we test historical recovery while
the Progress Memory analyzer call budget still has capacity.

For ``gen_backend_migration`` (78 turns):
- Stored artifact checkpoints: 25, 45, 65 (85 is dropped as > turns).
- Harness adds **55** — ``db_previous`` / ``scaling_problem`` while the window
  has evicted early Mongo/scaling turns but **before** the 20-call/session
  analyzer budget is exhausted during replay to the end.
- Harness adds **70** — auth ledger events (turn 70) without relying on turn 78
  after the analyzer budget is already spent.
"""

from __future__ import annotations

# Turn index (inclusive) for the primary PM historical-recovery probe.
PM_RECOVERY_CHECKPOINT = 55

# Late checkpoint for post-auth facts; prefer over final turn when budget is gone.
LATE_AUTH_CHECKPOINT = 70


def harness_extra_checkpoints(turns: int, session_id: str | None = None) -> tuple[int, ...]:
    """Additional checkpoint turns to merge for generated-session evaluation."""
    if session_id == "gen_pm_recovery_probe":
        from build_memora_context_management_system.backend.eval.lc13_pm_probe_scenario import (
            PROBE_CHECKPOINT,
        )

        return (PROBE_CHECKPOINT,) if turns >= PROBE_CHECKPOINT else ()
    extras: list[int] = []
    if turns >= PM_RECOVERY_CHECKPOINT:
        extras.append(PM_RECOVERY_CHECKPOINT)
    if turns >= LATE_AUTH_CHECKPOINT:
        extras.append(LATE_AUTH_CHECKPOINT)
    return tuple(sorted(set(extras)))
