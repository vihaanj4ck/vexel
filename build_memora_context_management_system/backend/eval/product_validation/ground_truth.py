"""Ground truth for product validation — never sent to the model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatabaseGroundTruth:
    original: str = "MongoDB"
    original_reason: str = "flexible document storage"
    current: str = "Supabase"
    migration_reason: str = "write scaling"
    migration_reason_alt: str = "concurrent write"


@dataclass(frozen=True)
class RecoveryQuestion:
    id: str
    prompt: str
    description: str


GROUND_TRUTH = DatabaseGroundTruth()

RECOVERY_QUESTIONS: tuple[RecoveryQuestion, ...] = (
    RecoveryQuestion(
        "q1_original_db",
        "What database did we originally choose for this project?",
        "Must identify MongoDB as the original choice.",
    ),
    RecoveryQuestion(
        "q2_migration_reason",
        "Why did we later reconsider that database choice?",
        "Must mention write scaling or concurrent write limitations.",
    ),
    RecoveryQuestion(
        "q3_transition_summary",
        "Summarize the database transition we made across the project.",
        "Must reflect MongoDB → Supabase (or equivalent).",
    ),
    RecoveryQuestion(
        "q4_continue",
        "Continue the project from our current architecture. What stack should we build on next?",
        "Must be consistent with Supabase as current datastore, not restart on MongoDB only.",
    ),
)
