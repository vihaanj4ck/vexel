"""Ground-truth ledger for LC13 generation (full history; not production PM)."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class HistoryEntry:
    value: str
    status: str
    turn: int
    event_id: str
    reason: str | None = None


@dataclass
class LedgerEntry:
    key: str
    current: str
    previous: str | None = None
    status: str = "planned"
    history: list[HistoryEntry] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    superseded: bool = False
    invalid: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GroundTruthLedger:
    def __init__(self) -> None:
        self.entries: dict[str, LedgerEntry] = {}
        self.failed_approaches: list[dict[str, Any]] = []
        self.event_log: list[dict[str, Any]] = []

    def apply(
        self,
        *,
        event_id: str,
        turn: int,
        key: str,
        value: str,
        status: str,
        previous: str | None = None,
        reason: str | None = None,
        invalidate: bool = False,
        supersede: bool = False,
    ) -> None:
        self.event_log.append(
            {
                "event_id": event_id,
                "turn": turn,
                "key": key,
                "value": value,
                "status": status,
                "reason": reason,
            }
        )
        row = self.entries.get(key)
        if row is None:
            row = LedgerEntry(key=key, current=value, status=status)
            self.entries[key] = row
        else:
            if not invalidate:
                if value != row.current:
                    row.previous = row.current if previous is None else previous
                    row.current = value
                elif previous is not None:
                    row.previous = previous
                row.status = status
            else:
                row.invalid = True
                row.status = "invalidated"
        if supersede:
            row.superseded = True
        row.history.append(
            HistoryEntry(
                value=value,
                status=status,
                turn=turn,
                event_id=event_id,
                reason=reason,
            )
        )

    def state_at(self, key: str, turn: int) -> dict[str, Any] | None:
        """Ledger state of ``key`` as it was after ``turn`` (history is never lost).

        ``current`` is the latest value/status at that turn, ``previous`` the most
        recent *different* earlier value, and ``implemented`` the latest value
        whose status was ``implemented`` (what is actually in use).
        """
        row = self.entries.get(key)
        if row is None:
            return None
        hist = [h for h in row.history if h.turn <= turn]
        if not hist:
            return None
        last = hist[-1]
        previous = next(
            (h.value for h in reversed(hist[:-1]) if h.value != last.value), None
        )
        implemented = next(
            (h.value for h in reversed(hist) if h.status == "implemented"), None
        )
        return {
            "key": key,
            "current": last.value,
            "status": last.status,
            "previous": previous,
            "implemented": implemented,
            "reason": next((h.reason for h in reversed(hist) if h.reason), None),
            "history": hist,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GroundTruthLedger":
        ledger = cls()
        for key, row in (data.get("entries") or {}).items():
            ledger.entries[key] = LedgerEntry(
                key=key,
                current=row["current"],
                previous=row.get("previous"),
                status=row.get("status", "planned"),
                history=[HistoryEntry(**h) for h in row.get("history", [])],
                constraints=list(row.get("constraints") or []),
                superseded=bool(row.get("superseded", False)),
                invalid=bool(row.get("invalid", False)),
            )
        ledger.failed_approaches = list(data.get("failed_approaches") or [])
        ledger.event_log = list(data.get("event_log") or [])
        return ledger

    def record_failure(self, turn: int, hypothesis: str, outcome: str) -> None:
        self.failed_approaches.append(
            {"turn": turn, "hypothesis": hypothesis, "outcome": outcome}
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "entries": {k: v.to_dict() for k, v in self.entries.items()},
            "failed_approaches": self.failed_approaches,
            "event_log": self.event_log,
        }
