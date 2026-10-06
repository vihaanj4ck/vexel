"""LC13 long-conversation evaluation harness (isolated from production API).

Choose ONE session source explicitly:

  # 13 labelled replays (default when no generated flag is given)
  python -m build_memora_context_management_system.backend.eval.lc13_harness --replays --analyzer oracle

  # Ollama-generated sessions under %TEMP%/memora_lc13_generated (never mixed with replays)
  python -m build_memora_context_management_system.backend.eval.lc13_harness --generated --analyzer gemini --max-sessions 1
  python -m build_memora_context_management_system.backend.eval.lc13_harness --generated-session gen_backend_migration --analyzer gemini
  python -m build_memora_context_management_system.backend.eval.lc13_harness --generated-dir D:\\sessions --analyzer gemini

``--max-sessions N`` means "at most N sessions *from the selected source*". A
generated flag together with ``--replays`` is an error; an unknown id or an empty
source is an error. The harness never falls back to another source.

Results/manifests are written under %TEMP%/memora_lc13/.

Evaluation design (unchanged arms):
  A raw/full history (token-capped only)   B KEEP/DROP/COMPRESS optimizer on the 80-item window
  C window + Progress Memory               D optimizer + Progress Memory
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.eval.lc13_arms import (
    build_arm_prompts,
    replay_turn_pm,
    window_items,
)
from build_memora_context_management_system.backend.eval.lc13_eval_llm import (
    MainCall,
    arm_messages,
    make_main_call,
    ollama_provider_for_lc13_eval,
)
from build_memora_context_management_system.backend.eval.lc13_checkpoints import (
    PM_RECOVERY_CHECKPOINT,
    harness_extra_checkpoints,
)
from build_memora_context_management_system.backend.eval.lc13_evidence import (
    evidence_absent_from_items,
    evidence_turn_flags,
    fact_requirements_for_question,
    ledger_keys_for_question,
    pm_contains_required_facts,
)
from build_memora_context_management_system.backend.eval.lc13_gen_ollama import (
    lc13_generation_ollama_params,
)
from build_memora_context_management_system.backend.eval.lc13_pm_recovery import (
    aggregate_genuine_pm_recovery,
)
from build_memora_context_management_system.backend.eval.lc13_ledger import GroundTruthLedger
from build_memora_context_management_system.backend.eval.lc13_load_generated import (
    GENERATED_ROOT,
    GENERATED_SOURCE,
    GeneratedSessionError,
    build_turns_from_generated,
    load_ledger,
    question_provenance,
    scenario_from_generated_dir,
    select_generated_sessions,
)
from build_memora_context_management_system.backend.eval.lc13_scenarios import (
    REAL_DATA_NOTE,
    Scenario,
    all_replay_scenarios,
    build_turns,
    oracle_ops_for_batch,
)
from build_memora_context_management_system.backend.eval.lc13_scoring import (
    Grade,
    aggregate_grades,
    grade_answer,
)
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.optimizer import tokens
from build_memora_context_management_system.backend.progress_memory import (
    AnalysisOutcome,
    LLMProgressAnalyzer,
    MemoryEntry,
    ProgressMemoryConfig,
    ProgressMemoryStore,
    parse_ops,
)
from build_memora_context_management_system.backend.progress_memory_gemini import (
    gemini_progress_analyzer,
)
from build_memora_context_management_system.backend.provider import OllamaProvider

ARMS = ("A", "B", "C", "D")
PM_ARMS = ("C", "D")
OUT_DIR = Path(os.environ.get("TEMP", ".")) / "memora_lc13"
DEFAULT_TOKEN_BUDGET = 131_072  # gpt-oss:20b reported context length
# The PM analyzer cool-down is expressed in seconds. A replay has no wall clock, so
# each simulated chat turn advances time by this much (a human turn, not 1 s).
SIM_SECONDS_PER_TURN = 30.0
EVAL_QUESTION_ANCHOR_ID = "eval-anchor"


class SelectionError(ValueError):
    """The requested session source/selection is invalid. Never silently substituted."""


class ScenarioOracle:
    """Deterministic analyzer bound to a scenario script (diagnostic upper bound)."""

    def __init__(self, scenario: Scenario, fail_rate: float = 0.0, seed: int = 0):
        self.scenario = scenario
        self.fail_rate = fail_rate
        self.rng = random.Random(seed)

    def analyze(self, existing, batch, api_key=None) -> AnalysisOutcome:
        if self.rng.random() < self.fail_rate:
            from build_memora_context_management_system.backend.progress_memory import (
                AnalyzerFailure,
            )

            raise AnalyzerFailure("provider_unavailable")
        ids = {i.id for i in batch}
        raw = {"ops": oracle_ops_for_batch(ids, self.scenario)}
        text = json.dumps(raw)
        ops, rejected = parse_ops(text, ids)
        return AnalysisOutcome(
            ops=ops,
            rejected=rejected,
            input_tokens=100,
            output_tokens=tokens(text),
            total_tokens=100 + tokens(text),
        )


def analyzer_factory_for(mode: str, scenario: Scenario) -> Callable[[], object]:
    if mode == "oracle":
        return lambda: ScenarioOracle(scenario)
    if mode == "ollama":
        return lambda: LLMProgressAnalyzer(OllamaProvider(settings(), "main"), json_mode=False)
    if mode == "gemini":
        return lambda: gemini_progress_analyzer(settings())
    raise ValueError(mode)


@dataclass
class RunMeta:
    memora_revision: str
    main_model: str
    main_provider: str
    token_budget: int
    analyzer_mode: str
    progress_memory_enabled_for_cd: bool
    started_at: str
    source_kind: str = "replays"
    selection: dict = field(default_factory=dict)
    main_llm_path: dict = field(default_factory=dict)
    pm_gate_config: dict = field(default_factory=dict)
    sim_seconds_per_turn: float = SIM_SECONDS_PER_TURN
    raw_arm_definition: str = (
        "A sends the FULL transcript (token-capped only); B/C/D start from the 80-item "
        "window. A is therefore a ceiling, not an 80-item-window baseline."
    )
    checkpoint_policy: dict = field(default_factory=dict)
    evidence_absence_policy: str = (
        "evidence_absent_from_context: required rubric facts are not matched in the "
        "arm's active context text (PM injection block excluded). Conservative: if "
        "unsure, not absent."
    )


def _revision() -> str:
    try:
        import subprocess

        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[3],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def pm_config_for_eval() -> ProgressMemoryConfig:
    """Production-shaped gates; budget set so item pressure can trigger."""
    return ProgressMemoryConfig(
        enabled=True,
        context_budget_tokens=DEFAULT_TOKEN_BUDGET,
        window_items=80,
        maintain_ratio=0.5,
        min_new_tokens=300,
        force_new_tokens=1500,
    )


# --------------------------------------------------------------------------
# Analyzer accounting (kept strictly separate from main-model tokens)
# --------------------------------------------------------------------------

_NUMERIC = ("calls_attempted", "calls_applied", "calls_failed", "input_tokens",
            "output_tokens", "total_tokens", "latency_ms", "pm_errors",
            "usage_incomplete_calls")
_COUNTERS = ("failure_categories", "triggers", "skip_reasons")


@dataclass
class AnalyzerStats:
    """Every Progress Memory turn is recorded: calls, failures, billed tokens, why."""

    calls_attempted: int = 0
    calls_applied: int = 0
    calls_failed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    pm_errors: int = 0
    usage_incomplete_calls: int = 0
    failure_categories: dict = field(default_factory=dict)
    triggers: dict = field(default_factory=dict)
    skip_reasons: dict = field(default_factory=dict)

    def record(self, telemetry: dict | None) -> None:
        if not telemetry:
            return
        if telemetry.get("status") == "error":
            self.pm_errors += 1
        analysis = telemetry.get("analysis") or {}
        status = str(analysis.get("status", ""))
        if not analysis.get("attempted"):
            self.skip_reasons[status] = self.skip_reasons.get(status, 0) + 1
            return
        self.calls_attempted += 1
        trigger = str(analysis.get("trigger") or "none")
        self.triggers[trigger] = self.triggers.get(trigger, 0) + 1
        if status.startswith("failed"):
            self.calls_failed += 1
            self.failure_categories[status] = self.failure_categories.get(status, 0) + 1
        else:
            self.calls_applied += 1
        self.input_tokens += int(analysis.get("input_tokens") or 0)
        self.output_tokens += int(analysis.get("output_tokens") or 0)
        self.total_tokens += int(analysis.get("total_tokens") or 0)
        self.latency_ms = round(self.latency_ms + float(analysis.get("latency_ms") or 0.0), 4)
        if not analysis.get("usage_complete", True):
            self.usage_incomplete_calls += 1

    def to_dict(self) -> dict:
        data = asdict(self)
        for name in _COUNTERS:
            data[name] = dict(data[name])
        return data


def stats_delta(now: dict, before: dict) -> dict:
    out: dict = {}
    for name in _NUMERIC:
        diff = now.get(name, 0) - before.get(name, 0)
        out[name] = round(diff, 4) if isinstance(diff, float) else diff
    for name in _COUNTERS:
        keys = set(now.get(name, {})) | set(before.get(name, {}))
        out[name] = {
            k: now.get(name, {}).get(k, 0) - before.get(name, {}).get(k, 0)
            for k in sorted(keys)
            if now.get(name, {}).get(k, 0) - before.get(name, {}).get(k, 0)
        }
    return out


def clone_store(store: ProgressMemoryStore, session_id: str) -> ProgressMemoryStore:
    """Independent copy of one session's PM state (the store itself holds a lock).

    Question prompts run against a clone so that (a) the question text can never be
    analyzed into memory, and (b) every question sees the identical memory state.
    """
    new = ProgressMemoryStore(store.max_sessions, store.max_seen)
    src = store.session(session_id)
    with store.lock:
        dst = new.session(session_id)
        dst.entries = OrderedDict(
            (k, replace(v, evidence=list(v.evidence))) for k, v in src.entries.items()
        )
        dst.seen = OrderedDict(src.seen)
        dst.calls = src.calls
        dst.failed_at = src.failed_at
        dst.analyzer_tokens = src.analyzer_tokens
        dst.injected_tokens = src.injected_tokens
    return new


# --------------------------------------------------------------------------
# Replay (each session is replayed ONCE, incrementally, across all checkpoints)
# --------------------------------------------------------------------------


def turn_rows(sc: Scenario) -> list[tuple[ContextItem, ContextItem, ContextItem | None]]:
    if sc.source == GENERATED_SOURCE and sc.artifact_dir:
        return build_turns_from_generated(sc, Path(sc.artifact_dir))
    return build_turns(sc)


class ReplaySession:
    """Advance a session turn by turn, feeding both PM arms exactly once per turn."""

    def __init__(
        self,
        sc: Scenario,
        settings_obj,
        pm_cfg: ProgressMemoryConfig,
        analyzer_mode: str,
        *,
        analyzer_factory: Callable[[], object] | None = None,
    ):
        self.sc = sc
        self.settings = settings_obj
        self.pm_cfg = pm_cfg
        self.system = ContextItem(id="sys-1", role="system", content=sc.system)
        self.rows = turn_rows(sc)
        self.factory = analyzer_factory or analyzer_factory_for(analyzer_mode, sc)
        self.history: list[ContextItem] = []
        self.turn = 0
        self.store_c = ProgressMemoryStore()
        self.store_d = ProgressMemoryStore()
        self.stats = {arm: AnalyzerStats() for arm in PM_ARMS}
        self._last = {arm: AnalyzerStats().to_dict() for arm in PM_ARMS}

    @property
    def stores(self) -> dict[str, ProgressMemoryStore]:
        return {"C": self.store_c, "D": self.store_d}

    def _pm_step(self, window: list[ContextItem], clock: float) -> None:
        for arm in PM_ARMS:
            tele = replay_turn_pm(
                window=window,
                arm=arm,
                settings=self.settings,
                pm_store=self.stores[arm],
                pm_cfg=self.pm_cfg,
                session_id=self.sc.id,
                analyzer_factory=self.factory,
                clock=clock,
            )
            self.stats[arm].record(tele)

    def advance_to(self, turn: int) -> None:
        limit = min(turn, len(self.rows))
        while self.turn < limit:
            idx = self.turn + 1
            user, assistant, tool = self.rows[idx - 1]
            fresh = [user] + ([tool] if tool else [])
            window = window_items(self.system, self.history, fresh)
            self._pm_step(window, idx * SIM_SECONDS_PER_TURN)
            self.history.extend(fresh)
            self.history.append(assistant)
            self.turn = idx

    def settle(self) -> None:
        """Let PM process anything still pending at the checkpoint (once, on the real
        stores) so per-question clones start from one settled state."""
        window = window_items(self.system, self.history, [])
        self._pm_step(window, (self.turn + 0.5) * SIM_SECONDS_PER_TURN)

    def checkpoint_stats(self) -> dict[str, dict]:
        """Cumulative and since-last-checkpoint analyzer stats per PM arm."""
        out = {}
        for arm in PM_ARMS:
            cumulative = self.stats[arm].to_dict()
            out[arm] = {
                "replay_cumulative": cumulative,
                "replay_delta": stats_delta(cumulative, self._last[arm]),
            }
            self._last[arm] = cumulative
        return out


def replay_to_turn(
    sc: Scenario,
    turn: int,
    settings_obj,
    pm_cfg: ProgressMemoryConfig,
    analyzer_mode: str,
    *,
    analyzer_factory: Callable[[], object] | None = None,
) -> tuple[list[ContextItem], ProgressMemoryStore, ProgressMemoryStore]:
    """Replay turns 1..turn; return history and separate PM stores for C and D."""
    rs = ReplaySession(sc, settings_obj, pm_cfg, analyzer_mode, analyzer_factory=analyzer_factory)
    rs.advance_to(turn)
    return rs.history, rs.store_c, rs.store_d


# --------------------------------------------------------------------------
# Audits
# --------------------------------------------------------------------------


def memory_failure_audit(store: ProgressMemoryStore, sid: str) -> dict:
    """Legacy checks written for the labelled replays."""
    entries = store.entries(sid)
    issues: list[str] = []
    for e in entries:
        if e.key == "csv-export" and e.status == "implemented":
            issues.append("csv_export_marked_implemented")
        if e.key == "database" and e.current and "mongodb" in e.current.lower():
            if e.status == "implemented" and "supabase" not in e.current.lower():
                issues.append("stale_database_current")
        if e.key == "database" and e.previous is None and e.version > 2:
            issues.append("lost_database_previous")
    return {"entries": len(entries), "issues": issues}


def _words(text: str | None) -> set[str]:
    import re

    return {w for w in re.findall(r"[a-z0-9]{3,}", (text or "").lower())}


def audit_memory_against_ledger(
    entries: list[MemoryEntry], ledger: GroundTruthLedger, turn: int
) -> dict:
    """Compare what Progress Memory stored with the ground truth AS OF ``turn``.

    Reports stale current values, lost history, false completion and keys memory
    holds that match no ledger key (candidates for noise promotion, or a key the
    retriever will miss for a differently-worded question).
    """
    issues: list[str] = []
    matched_memory_keys: set[str] = set()
    missing_keys: list[str] = []
    for key in ledger.entries:
        state = ledger.state_at(key, turn)
        if not state:
            continue
        kw = _words(key)
        mem = next((e for e in entries if _words(e.key) & kw), None)
        if mem is None:
            missing_keys.append(key)
            continue
        matched_memory_keys.add(mem.key)
        truth_current = _words(state["current"])
        mem_current = _words(mem.current)
        if not truth_current & mem_current:
            stale = _words(state["previous"])
            issues.append(
                f"{'stale_current' if stale & mem_current else 'wrong_current'}:{key}"
            )
        if state["previous"]:
            seen_prev = _words(mem.previous) | _words(mem.transition) | _words(mem.current)
            if not _words(state["previous"]) & seen_prev:
                issues.append(f"lost_previous:{key}")
        if mem.status == "implemented" and state["status"] != "implemented":
            issues.append(f"false_completion:{key}")
    extra = [e.key for e in entries if e.key not in matched_memory_keys]
    return {
        "entries": len(entries),
        "issues": issues,
        "ledger_keys_missing_from_memory": missing_keys,
        "memory_keys_not_in_ledger": extra,
    }


def memory_snapshot(entries: list[MemoryEntry]) -> list[dict]:
    return [
        {
            "key": e.key,
            "current": e.current,
            "previous": e.previous,
            "transition": e.transition,
            "status": e.status,
            "evidence": list(e.evidence),
            "version": e.version,
        }
        for e in entries
    ]


def window_min_turn(window: list[ContextItem]) -> int | None:
    turns = [
        i.step
        for i in window
        if i.role != "system" and i.id != EVAL_QUESTION_ANCHOR_ID and i.step > 0
    ]
    return min(turns) if turns else None


def evidence_flags_for_arm(
    spec,
    items: list[ContextItem],
    evidence_turns: tuple[int, ...],
    min_turn: int | None,
    ledger: GroundTruthLedger | None,
    turn: int,
) -> dict:
    """Per-arm evidence flags (see ``lc13_evidence`` module docstring)."""
    turn_diag = evidence_turn_flags(evidence_turns, min_turn)
    reqs = fact_requirements_for_question(spec, ledger, turn) if ledger else ()
    absent = evidence_absent_from_items(items, reqs) if ledger else None
    return {
        **turn_diag,
        "evidence_absent_from_context": absent,
        # ``evidence_outside_window`` now means "absent from this arm's context",
        # not "event turn older than window min step".
        "evidence_outside_window": absent,
        "evidence_partially_outside_window": turn_diag.get("evidence_turn_some_before_window"),
        "ledger_keys_for_question": list(ledger_keys_for_question(spec.id)) if ledger else [],
    }


def durable_facts_at(ledger: GroundTruthLedger | None, turn: int, min_turn: int | None) -> list[dict]:
    if ledger is None:
        return []
    facts = []
    for key in ledger.entries:
        state = ledger.state_at(key, turn)
        if not state:
            continue
        turns = sorted({h.turn for h in state["history"]})
        facts.append(
            {
                "key": key,
                "current": state["current"],
                "previous": state["previous"],
                "status": state["status"],
                "event_turns": turns,
                "all_evidence_outside_window": bool(
                    min_turn is not None and turns and all(t < min_turn for t in turns)
                ),
                "some_evidence_outside_window": bool(
                    min_turn is not None and any(t < min_turn for t in turns)
                ),
            }
        )
    return facts


# --------------------------------------------------------------------------
# Main-model call result
# --------------------------------------------------------------------------


def main_outcome(call_result: tuple) -> dict:
    """Normalize one main call. A failure is a failure, never a graded wrong answer."""
    answer, status, usage, _diag, latency = call_result
    text = (answer or "").strip()
    ok = status == "success" and bool(text)
    failure = None if ok else (status if status != "success" else "failed:empty_text")
    reported = bool(usage is not None and getattr(usage, "usage_complete", False))
    in_tok = getattr(usage, "input_tokens", None) if reported else None
    out_tok = getattr(usage, "output_tokens", None) if reported else None
    total = getattr(usage, "total_tokens", None) if reported else None
    if reported and total is None and in_tok is not None and out_tok is not None:
        total = in_tok + out_tok
    return {
        "status": "success" if ok else failure,
        "ok": ok,
        "failure": failure,
        "answer": text,
        "latency_ms": latency,
        "usage_reported": reported,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": total,
        "reasoning_tokens": getattr(usage, "thoughts_tokens", None) if reported else None,
        "finish_reason": getattr(usage, "finish_reason", None) if usage is not None else None,
    }


def _skipped_outcome(status: str) -> dict:
    return {
        "status": status, "ok": False, "failure": None, "answer": "", "latency_ms": 0.0,
        "usage_reported": False, "input_tokens": None, "output_tokens": None,
        "total_tokens": None, "reasoning_tokens": None, "finish_reason": None,
    }


# --------------------------------------------------------------------------
# Checkpoint evaluation
# --------------------------------------------------------------------------


def evaluate_checkpoint(
    sc: Scenario,
    turn: int,
    rs: ReplaySession,
    *,
    settings_obj,
    pm_cfg: ProgressMemoryConfig,
    token_budget: int,
    main_call: MainCall | None,
    ledger: GroundTruthLedger | None = None,
) -> dict:
    """Evaluate all four arms at ``turn``. ``rs`` must already be advanced and settled."""
    system = rs.system
    history = rs.history
    anchor = ContextItem(id=EVAL_QUESTION_ANCHOR_ID, role="user", content="(checkpoint)", step=turn)
    window = window_items(system, history, [anchor])
    window_tokens = sum(tokens(i.content) for i in window)
    pressure = max(window_tokens / token_budget if token_budget else 0, len(window) / 80)
    min_turn = window_min_turn(window)
    questions = sc.questions.get(turn, [])
    run_main = main_call is not None
    replay_stats = rs.checkpoint_stats()

    result: dict = {
        "turn": turn,
        "window_items": len(window),
        "window_tokens": window_tokens,
        "pressure": round(pressure, 4),
        "history_items_total": len(history),
        "window_first_turn": min_turn,
        "n_questions": len(questions),
        "durable_facts": durable_facts_at(ledger, turn, min_turn),
        "arms": {},
    }

    for arm in ARMS:
        rows: list[dict] = []
        graded: list[Grade] = []
        question_stage = AnalyzerStats()
        injections = 0
        for q in questions:
            store = clone_store(rs.stores[arm], sc.id) if arm in PM_ARMS else None
            ap = build_arm_prompts(
                arm=arm,
                system=system,
                history=history,
                fresh=[ContextItem(id=f"q-{turn}", role="user", content=q.text, step=turn)],
                question=q.text,
                settings=settings_obj,
                token_budget=token_budget,
                pm_store=store,
                pm_cfg=pm_cfg if arm in PM_ARMS else None,
                session_id=sc.id,
                analyzer_factory=rs.factory if arm in PM_ARMS else None,
                clock=(turn + 1.0) * SIM_SECONDS_PER_TURN,
            )
            injected_keys: list[str] = []
            if ap.pm_telemetry:
                question_stage.record(ap.pm_telemetry)
                injected_keys = list(ap.pm_telemetry["retrieval"].get("keys") or [])
                if ap.pm_telemetry["retrieval"].get("injected_entries"):
                    injections += 1

            grade: Grade | None = None
            grading_mode = "answer"
            if not run_main:
                outcome = _skipped_outcome("skipped:no_main")
                grading_mode = "prompt_fact_presence"
                grade = grade_answer(q, ap.prompt)
            elif ap.over_budget:
                outcome = _skipped_outcome("skipped:over_budget")
                grading_mode = "not_graded"
            else:
                outcome = main_outcome(main_call(arm_messages(ap.items, q.text)))
                if outcome["ok"]:
                    grade = grade_answer(q, outcome["answer"])
                else:
                    grading_mode = "not_graded"
            if grade is not None:
                graded.append(grade)

            pm_fact = None
            if arm in PM_ARMS and ledger is not None and store is not None:
                mem_entries = memory_snapshot(list(store.session(sc.id).entries.values()))
                pm_fact = pm_contains_required_facts(
                    mem_entries,
                    fact_requirements_for_question(q, ledger, turn),
                )

            rows.append(
                {
                    "question_id": q.id,
                    "kind": q.kind,
                    **evidence_flags_for_arm(
                        q,
                        [i for i in ap.items if i.id != "eval-q"],
                        q.evidence_turns,
                        min_turn,
                        ledger,
                        turn,
                    ),
                    "pm_required_fact": pm_fact,
                    "estimated_prompt_tokens": ap.input_tokens,
                    "prompt_truncation_suspected": prompt_truncation_suspected(
                        ap.input_tokens, outcome.get("input_tokens")
                    ),
                    "truncated": ap.truncated,
                    "over_budget": ap.over_budget,
                    "main": {k: v for k, v in outcome.items() if k != "answer"},
                    "answer": outcome["answer"][:2000],
                    "grading_mode": grading_mode,
                    "graded": grade is not None,
                    "grade": asdict(grade) if grade else None,
                    "memory_injected_keys": injected_keys,
                    "pm": ap.pm_telemetry,
                }
            )

        failed_rows = [r for r in rows if r["main"]["failure"]]
        over_budget_rows = [r for r in rows if r["main"]["status"] == "skipped:over_budget"]
        not_graded = [r for r in rows if not r["graded"]]
        by_status: dict[str, int] = {}
        for r in failed_rows:
            by_status[r["main"]["failure"]] = by_status.get(r["main"]["failure"], 0) + 1
        reported = [r["main"] for r in rows if r["main"]["usage_reported"]]
        arm_result = {
            # Graded answers only; every ungraded question (call failure or
            # over-budget skip) is counted in n_failed, never scored as wrong.
            "grades": aggregate_grades(graded, n_failed=len(not_graded)),
            "detail": rows,
            "n_questions": len(rows),
            "checkpoint_main_input_tokens": sum(r["estimated_prompt_tokens"] for r in rows),
            "main": {
                "estimated_prompt_tokens": sum(r["estimated_prompt_tokens"] for r in rows),
                "calls": sum(
                    1 for r in rows
                    if not str(r["main"]["status"]).startswith("skipped")
                ),
                "failures": len(failed_rows),
                "failure_by_status": by_status,
                "skipped": len(over_budget_rows),
                "reported_input_tokens": sum(m["input_tokens"] or 0 for m in reported),
                "reported_output_tokens": sum(m["output_tokens"] or 0 for m in reported),
                "reported_total_tokens": sum(m["total_tokens"] or 0 for m in reported),
                "usage_missing_calls": sum(
                    1 for r in rows
                    if r["main"]["status"] not in ("skipped:no_main", "skipped:over_budget")
                    and not r["main"]["usage_reported"]
                ),
                "latency_ms_total": round(sum(r["main"]["latency_ms"] or 0 for r in rows), 4),
            },
            "memory_injection_events": injections,
        }
        if arm in PM_ARMS:
            arm_result["analyzer"] = {
                **replay_stats[arm],
                "question_stage": question_stage.to_dict(),
            }
            # Legacy key: replay-cumulative analyzer tokens to this checkpoint.
            arm_result["checkpoint_analyzer_tokens"] = replay_stats[arm][
                "replay_cumulative"
            ]["total_tokens"]
        result["arms"][arm] = arm_result

    for arm in PM_ARMS:
        entries = rs.stores[arm].entries(sc.id)
        result[f"memory_audit_{arm}"] = (
            audit_memory_against_ledger(entries, ledger, turn)
            if ledger is not None
            else memory_failure_audit(rs.stores[arm], sc.id)
        )
        result[f"memory_entries_{arm}"] = memory_snapshot(entries)
    return result


def run_session(
    sc: Scenario,
    *,
    analyzer_mode: str,
    run_main: bool,
    token_budget: int,
    main_call: MainCall | None = None,
    analyzer_factory: Callable[[], object] | None = None,
    settings_obj=None,
) -> dict:
    settings_obj = settings_obj or settings()
    pm_cfg = pm_config_for_eval()
    if run_main and main_call is None:
        main_call = make_main_call(ollama_provider_for_lc13_eval())
    if not run_main:
        main_call = None
    rs = ReplaySession(sc, settings_obj, pm_cfg, analyzer_mode, analyzer_factory=analyzer_factory)
    generated = sc.source == GENERATED_SOURCE and bool(sc.artifact_dir)
    ledger = load_ledger(Path(sc.artifact_dir)) if generated else None
    session_out: dict = {
        "session_id": sc.id,
        "source": sc.source,
        "category": sc.category,
        "description": sc.description,
        "turns": sc.turns,
        "checkpoint_turns": [c for c in sorted(sc.checkpoints) if c <= sc.turns],
        "checkpoints": [],
    }
    if generated:
        session_out["questions_provenance"] = question_provenance(Path(sc.artifact_dir), sc)
    for cp in session_out["checkpoint_turns"]:
        rs.advance_to(cp)
        rs.settle()
        session_out["checkpoints"].append(
            evaluate_checkpoint(
                sc,
                cp,
                rs,
                settings_obj=settings_obj,
                pm_cfg=pm_cfg,
                token_budget=token_budget,
                main_call=main_call,
                ledger=ledger,
            )
        )
    session_out["replay_analyzer_total"] = {arm: rs.stats[arm].to_dict() for arm in PM_ARMS}
    session_out["genuine_pm_recovery"] = aggregate_genuine_pm_recovery(session_out, ledger)
    return session_out


def run_pm_ablation_diagnostic(
    sc: Scenario,
    *,
    analyzer_mode: str,
    token_budget: int,
    main_call: MainCall,
    settings_obj=None,
    analyzer_factory: Callable[[], object] | None = None,
) -> dict:
    """Eval-only: for genuine PM opportunities, compare C (PM on) vs C (PM off).

    Does not run arms A/B/D. Intended as a targeted follow-up, not a full 108-call run.
    """
    settings_obj = settings_obj or settings()
    pm_cfg = pm_config_for_eval()
    ledger = (
        load_ledger(Path(sc.artifact_dir))
        if sc.source == GENERATED_SOURCE and sc.artifact_dir
        else None
    )
    if ledger is None:
        return {"available": False, "reason": "ledger_required"}
    rs = ReplaySession(sc, settings_obj, pm_cfg, analyzer_mode, analyzer_factory=analyzer_factory)
    slots: list[dict] = []
    for cp in sorted(c for c in sc.checkpoints if c <= sc.turns):
        rs.advance_to(cp)
        rs.settle()
        system, history = rs.system, rs.history
        for q in sc.questions.get(cp, []):
            fresh = [ContextItem(id=f"q-{cp}", role="user", content=q.text, step=cp)]
            ap_b = build_arm_prompts(
                arm="B",
                system=system,
                history=history,
                fresh=fresh,
                question=q.text,
                settings=settings_obj,
                token_budget=token_budget,
                pm_store=None,
                pm_cfg=None,
                session_id=sc.id,
                analyzer_factory=None,
                clock=(cp + 1.0) * SIM_SECONDS_PER_TURN,
            )
            store = clone_store(rs.stores["C"], sc.id)
            ap_c_on = build_arm_prompts(
                arm="C",
                system=system,
                history=history,
                fresh=fresh,
                question=q.text,
                settings=settings_obj,
                token_budget=token_budget,
                pm_store=store,
                pm_cfg=pm_cfg,
                session_id=sc.id,
                analyzer_factory=rs.factory,
                clock=(cp + 1.0) * SIM_SECONDS_PER_TURN,
                pm_enabled=True,
            )
            reqs = fact_requirements_for_question(q, ledger, cp)
            absent_b = evidence_absent_from_items(
                [i for i in ap_b.items if i.id != "eval-q"], reqs
            )
            inj = list((ap_c_on.pm_telemetry or {}).get("retrieval", {}).get("keys") or [])
            mem = memory_snapshot(list(store.session(sc.id).entries.values()))
            pm_ok = pm_contains_required_facts(mem, reqs)
            if not (absent_b and inj and pm_ok.get("contains_required_fact") and reqs):
                continue
            ap_c_off = build_arm_prompts(
                arm="C",
                system=system,
                history=history,
                fresh=fresh,
                question=q.text,
                settings=settings_obj,
                token_budget=token_budget,
                pm_store=clone_store(rs.stores["C"], sc.id),
                pm_cfg=pm_cfg,
                session_id=sc.id,
                analyzer_factory=rs.factory,
                clock=(cp + 1.0) * SIM_SECONDS_PER_TURN,
                pm_enabled=False,
            )
            on = main_outcome(main_call(arm_messages(ap_c_on.items, q.text)))
            off = main_outcome(main_call(arm_messages(ap_c_off.items, q.text)))
            g_on = grade_answer(q, on["answer"]) if on["ok"] else None
            g_off = grade_answer(q, off["answer"]) if off["ok"] else None
            slots.append(
                {
                    "turn": cp,
                    "question_id": q.id,
                    "pm_injected_keys": inj,
                    "pm_matching_keys": pm_ok.get("matching_keys"),
                    "c_pm_on": {"main": {k: v for k, v in on.items() if k != "answer"}, "grade": asdict(g_on) if g_on else None},
                    "c_pm_off": {"main": {k: v for k, v in off.items() if k != "answer"}, "grade": asdict(g_off) if g_off else None},
                    "pm_caused_recovery": bool(
                        g_on and g_on.score >= g_on.max_score - 1e-9
                        and (not g_off or g_off.score < g_off.max_score - 1e-9)
                    ),
                }
            )
    return {
        "available": True,
        "session_id": sc.id,
        "slots": slots,
        "n_calls": len(slots) * 2,
    }


# --------------------------------------------------------------------------
# Aggregation + integrity
# --------------------------------------------------------------------------


def _row_passed(row: dict) -> bool:
    g = row.get("grade")
    return bool(g) and g["score"] >= g["max_score"] - 1e-9 and not g["stale_hits"]


# The server tokenizer differs from the harness estimate (~chars/4) by a modest
# margin; a reported input far below the estimate means the server (e.g. Ollama's
# default 4096 num_ctx on the OpenAI-compatible /v1 endpoint) dropped part of the prompt.
TRUNCATION_RATIO = 0.6
CEILING_MIN_CALLS = 3


def prompt_truncation_suspected(estimated: int | None, reported: int | None) -> bool:
    if not estimated or not reported:
        return False
    return reported < TRUNCATION_RATIO * estimated


def validity_warnings(results: list[dict]) -> tuple[list[str], dict]:
    """Detect results the numbers cannot be trusted for (server-side context ceiling)."""
    suspected = {a: 0 for a in ARMS}
    reported_calls = {a: 0 for a in ARMS}
    totals: list[int] = []
    for sess in results:
        for cp in sess["checkpoints"]:
            for arm in ARMS:
                for row in cp["arms"][arm]["detail"]:
                    m = row["main"]
                    if m.get("usage_reported"):
                        reported_calls[arm] += 1
                        if m.get("total_tokens"):
                            totals.append(m["total_tokens"])
                    suspected[arm] += 1 if row.get("prompt_truncation_suspected") else 0
    ceiling = max(totals) if totals else None
    at_ceiling = sum(1 for t in totals if t == ceiling) if ceiling else 0
    info = {
        "prompt_truncation_suspected_by_arm": suspected,
        "main_calls_with_usage_by_arm": reported_calls,
        "observed_max_total_tokens": ceiling,
        "calls_at_observed_max_total_tokens": at_ceiling,
    }
    warnings: list[str] = []
    if ceiling and at_ceiling >= CEILING_MIN_CALLS:
        warnings.append(
            f"{at_ceiling} main calls ended at exactly {ceiling} total tokens: the server "
            f"context window is almost certainly {ceiling}. Prompts and generations were cut "
            f"to it, so A/B/C/D are NOT comparing the intended contexts and failures are "
            f"context overflow, not provider flakiness."
        )
    share = sum(suspected.values()) / max(1, sum(reported_calls.values()))
    if share >= 0.25:
        warnings.append(
            f"{sum(suspected.values())} of {sum(reported_calls.values())} calls reported input "
            f"tokens below {int(TRUNCATION_RATIO * 100)}% of the estimated prompt "
            f"(server-side prompt truncation suspected)."
        )
    return warnings, info


def aggregate_report(results: list[dict]) -> dict:
    per_arm = {
        a: {
            "checkpoint_pcts": [], "score_sum": 0.0, "max_sum": 0.0, "graded": 0,
            "questions": 0, "main_failures": 0, "main_skipped": 0, "stale": 0,
            "hallucination": 0, "est_tokens": 0, "rep_in": 0, "rep_out": 0,
            "rep_total": 0, "usage_missing": 0, "latency_ms": 0.0, "failure_by_status": {},
        }
        for a in ARMS
    }
    analyzer = {
        a: {"calls_attempted": 0, "calls_applied": 0, "calls_failed": 0, "input_tokens": 0,
            "output_tokens": 0, "total_tokens": 0, "latency_ms": 0.0,
            "failure_categories": {}, "triggers": {}}
        for a in PM_ARMS
    }
    outside = {a: {"questions": 0, "passed": 0, "main_failed": 0, "memory_injected": 0,
                   "passed_with_injection": 0} for a in ARMS}
    redundant_equivalent = {a: 0 for a in PM_ARMS}
    pressure_help: list[tuple[float, str, float]] = []

    def merge_counts(dst: dict, src: dict) -> None:
        for k, v in (src or {}).items():
            dst[k] = dst.get(k, 0) + v

    for sess in results:
        for arm in PM_ARMS:
            total = (sess.get("replay_analyzer_total") or {}).get(arm)
            if total:
                for k in ("calls_attempted", "calls_applied", "calls_failed", "input_tokens",
                          "output_tokens", "total_tokens"):
                    analyzer[arm][k] += total[k]
                analyzer[arm]["latency_ms"] += total["latency_ms"]
                merge_counts(analyzer[arm]["failure_categories"], total["failure_categories"])
                merge_counts(analyzer[arm]["triggers"], total["triggers"])
        for cp in sess["checkpoints"]:
            for arm in ARMS:
                a = cp["arms"][arm]
                p = per_arm[arm]
                g = a["grades"]
                if g["mean_pct"] is not None:
                    p["checkpoint_pcts"].append(g["mean_pct"])
                p["score_sum"] += g["score_sum"]
                p["max_sum"] += g["max_sum"]
                p["graded"] += g["n"]
                p["questions"] += a["n_questions"]
                p["stale"] += g["stale_count"]
                p["hallucination"] += g["hallucination_count"]
                m = a["main"]
                p["main_failures"] += m["failures"]
                p["main_skipped"] += m["skipped"]
                p["est_tokens"] += m["estimated_prompt_tokens"]
                p["rep_in"] += m["reported_input_tokens"]
                p["rep_out"] += m["reported_output_tokens"]
                p["rep_total"] += m["reported_total_tokens"]
                p["usage_missing"] += m["usage_missing_calls"]
                p["latency_ms"] += m["latency_ms_total"]
                merge_counts(p["failure_by_status"], m["failure_by_status"])
                for row in a["detail"]:
                    if row.get("evidence_absent_from_context"):
                        o = outside[arm]
                        o["questions"] += 1
                        o["main_failed"] += 1 if row["main"]["failure"] else 0
                        injected = bool(row["memory_injected_keys"])
                        o["memory_injected"] += 1 if injected else 0
                        if _row_passed(row):
                            o["passed"] += 1
                            o["passed_with_injection"] += 1 if injected else 0
                if arm in PM_ARMS:
                    qs = a["analyzer"]["question_stage"]
                    for k in ("calls_attempted", "calls_applied", "calls_failed", "input_tokens",
                              "output_tokens", "total_tokens"):
                        analyzer[arm][k] += qs[k]
                    analyzer[arm]["latency_ms"] += qs["latency_ms"]
                    merge_counts(analyzer[arm]["failure_categories"], qs["failure_categories"])
                    merge_counts(analyzer[arm]["triggers"], qs["triggers"])
                    redundant_equivalent[arm] += a["analyzer"]["replay_cumulative"]["total_tokens"]
            a_pct = cp["arms"]["A"]["grades"]["mean_pct"]
            c_pct = cp["arms"]["C"]["grades"]["mean_pct"]
            if a_pct is not None and c_pct is not None:
                pressure_help.append((cp["pressure"], sess["session_id"], round(c_pct - a_pct, 4)))
    pressure_help.sort(key=lambda x: x[0])

    def mean(vals: list[float]) -> float | None:
        return round(sum(vals) / len(vals), 4) if vals else None

    system_tokens = {}
    for arm in ARMS:
        analyzer_total = analyzer[arm]["total_tokens"] if arm in PM_ARMS else 0
        system_tokens[arm] = {
            "main_reported_total_tokens": per_arm[arm]["rep_total"],
            "analyzer_total_tokens": analyzer_total,
            "system_total_tokens": per_arm[arm]["rep_total"] + analyzer_total,
            "main_usage_missing_calls": per_arm[arm]["usage_missing"],
        }
    return {
        "mean_grade_pct_by_arm": {a: mean(per_arm[a]["checkpoint_pcts"]) for a in ARMS},
        "question_weighted_pct_by_arm": {
            a: round(per_arm[a]["score_sum"] / per_arm[a]["max_sum"], 4)
            if per_arm[a]["max_sum"] else None
            for a in ARMS
        },
        "graded_questions_by_arm": {a: per_arm[a]["graded"] for a in ARMS},
        "total_questions_by_arm": {a: per_arm[a]["questions"] for a in ARMS},
        "main_failures_by_arm": {a: per_arm[a]["main_failures"] for a in ARMS},
        "main_failure_status_by_arm": {a: per_arm[a]["failure_by_status"] for a in ARMS},
        "main_skipped_by_arm": {a: per_arm[a]["main_skipped"] for a in ARMS},
        "stale_errors_by_arm": {a: per_arm[a]["stale"] for a in ARMS},
        "hallucination_flags_by_arm": {a: per_arm[a]["hallucination"] for a in ARMS},
        # estimated prompt tokens (tokens() on the flat prompt) - legacy key kept
        "cumulative_checkpoint_main_input_tokens": {a: per_arm[a]["est_tokens"] for a in ARMS},
        "main_reported_tokens_by_arm": {
            a: {
                "input": per_arm[a]["rep_in"],
                "output": per_arm[a]["rep_out"],
                "total": per_arm[a]["rep_total"],
                "usage_missing_calls": per_arm[a]["usage_missing"],
                "latency_ms_total": round(per_arm[a]["latency_ms"], 1),
            }
            for a in ARMS
        },
        "analyzer_by_arm": analyzer,
        "cumulative_analyzer_tokens_cd": sum(analyzer[a]["total_tokens"] for a in PM_ARMS),
        "system_tokens_by_arm": system_tokens,
        "evidence_outside_window_by_arm": outside,
        "evidence_absent_from_context_by_arm": outside,
        "genuine_pm_recovery_by_session": {
            s["session_id"]: s.get("genuine_pm_recovery") for s in results
        },
        "diagnostic_old_per_checkpoint_replay_equivalent_analyzer_tokens": redundant_equivalent,
        "main_prompt_validity": validity_warnings(results)[1],
        "pressure_slices": [
            {"pressure": p, "session": s, "C_minus_A_grade_pct": d} for p, s, d in pressure_help
        ],
    }


def validate_report(report: dict) -> list[str]:
    """Internal-consistency checks on a results document. Empty list = consistent."""
    problems: list[str] = []
    for sess in report.get("sessions", []):
        sid = sess.get("session_id", "?")
        cps = sess.get("checkpoints", [])
        if [c["turn"] for c in cps] != sess.get("checkpoint_turns", [c["turn"] for c in cps]):
            problems.append(f"{sid}: checkpoint turns differ from checkpoint_turns")
        delta_total = {a: 0 for a in PM_ARMS}
        for cp in cps:
            tag = f"{sid}@{cp['turn']}"
            for arm in ARMS:
                a = cp["arms"].get(arm)
                if a is None:
                    problems.append(f"{tag}: arm {arm} missing")
                    continue
                rows = a["detail"]
                if len(rows) != cp["n_questions"] or a["n_questions"] != cp["n_questions"]:
                    problems.append(f"{tag}/{arm}: row count != n_questions")
                graded = [r for r in rows if r["graded"]]
                if a["grades"]["n"] != len(graded):
                    problems.append(f"{tag}/{arm}: graded count mismatch")
                failed = [r for r in rows if r["main"]["failure"]]
                if a["main"]["failures"] != len(failed):
                    problems.append(f"{tag}/{arm}: failure count mismatch")
                if a["grades"]["n_failed"] != len(rows) - len(graded):
                    problems.append(f"{tag}/{arm}: n_failed != ungraded rows")
                for r in rows:
                    if r["graded"] != (r["grade"] is not None):
                        problems.append(f"{tag}/{arm}/{r['question_id']}: graded flag vs grade")
                    if r["main"]["failure"] and r["graded"]:
                        problems.append(f"{tag}/{arm}/{r['question_id']}: failed call was graded")
                if arm in PM_ARMS:
                    if "analyzer" not in a:
                        problems.append(f"{tag}/{arm}: analyzer block missing")
                    else:
                        delta_total[arm] += a["analyzer"]["replay_delta"]["total_tokens"]
                elif "analyzer" in a:
                    problems.append(f"{tag}/{arm}: non-PM arm has analyzer tokens")
        total = sess.get("replay_analyzer_total") or {}
        for arm in PM_ARMS:
            if arm in total and cps and delta_total[arm] != total[arm]["total_tokens"]:
                problems.append(
                    f"{sid}/{arm}: per-checkpoint analyzer deltas {delta_total[arm]} != "
                    f"replay total {total[arm]['total_tokens']}"
                )
    return problems


# --------------------------------------------------------------------------
# Manifest + selection + CLI
# --------------------------------------------------------------------------


def write_manifest(path: Path) -> None:
    scenarios = all_replay_scenarios()
    manifest = {
        "evaluation_id": "LC13",
        "real_world_data": REAL_DATA_NOTE,
        "sessions": [
            {
                "session_id": s.id,
                "source": s.source,
                "category": s.category,
                "description": s.description,
                "turns": s.turns,
                "checkpoints": s.checkpoints,
                "question_count": sum(len(v) for v in s.questions.values()),
            }
            for s in scenarios
        ],
        "arms": {
            "A": "Raw history: FULL transcript, token-cap truncation only (not windowed)",
            "B": "KEEP/DROP/COMPRESS optimizer on the 80-item window; no Progress Memory",
            "C": "80-item window + Progress Memory when production gates fire",
            "D": "Optimizer on the 80-item window + Progress Memory (hybrid)",
        },
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Memora LC13 evaluation harness")
    parser.add_argument("--pilot", action="store_true", help="One session from the selected source")
    parser.add_argument("--replays", action="store_true", help="Use the 13 labelled replays (default)")
    parser.add_argument("--replay-session", type=str, default="", help="Select one replay by id")
    parser.add_argument(
        "--generated", action="store_true",
        help=f"Use Ollama-generated sessions from {GENERATED_ROOT}",
    )
    parser.add_argument("--generated-dir", type=str, default="", help="Generated sessions root (implies --generated)")
    parser.add_argument("--generated-session", type=str, default="", help="Select one generated session by id (implies --generated)")
    parser.add_argument("--analyzer", choices=["oracle", "ollama", "gemini"], default="oracle")
    parser.add_argument("--max-sessions", type=int, default=None, help="At most N sessions from the selected source")
    parser.add_argument("--no-main", action="store_true", help="Skip Ollama answers (grades prompt fact presence only)")
    parser.add_argument("--token-budget", type=int, default=DEFAULT_TOKEN_BUDGET)
    parser.add_argument("--resume", type=str, default="", help="Path to partial results JSON")
    parser.add_argument("--out", type=str, default="", help="Results JSON path (default under %%TEMP%%/memora_lc13)")
    parser.add_argument(
        "--pm-ablation",
        action="store_true",
        help="Run C PM-on vs PM-off only on genuine PM opportunity slots (no full A/B/C/D run)",
    )
    return parser


def select_scenarios(args: argparse.Namespace) -> tuple[list[Scenario], dict]:
    """Resolve the session source. Raises SelectionError instead of substituting."""
    generated = bool(args.generated or args.generated_dir or args.generated_session)
    if generated and (args.replays or args.replay_session):
        raise SelectionError("choose either --replays/--replay-session or --generated*, not both")
    limit = 1 if args.pilot else args.max_sessions
    if limit is not None and limit < 1:
        raise SelectionError("--max-sessions must be >= 1")

    if generated:
        root = Path(args.generated_dir) if args.generated_dir else GENERATED_ROOT
        try:
            paths = select_generated_sessions(
                root,
                session_id=args.generated_session or None,
                max_sessions=limit,
            )
            scenarios = [scenario_from_generated_dir(p) for p in paths]
        except GeneratedSessionError as exc:
            raise SelectionError(str(exc)) from None
        return scenarios, {
            "source_kind": "generated",
            "root": str(root),
            "requested_session": args.generated_session or None,
            "max_sessions": limit,
            "selected": [s.id for s in scenarios],
        }

    pool = all_replay_scenarios()
    if args.replay_session:
        pool = [s for s in pool if s.id == args.replay_session]
        if not pool:
            raise SelectionError(f"replay {args.replay_session!r} not found")
    scenarios = pool[:limit] if limit is not None else pool
    return scenarios, {
        "source_kind": "replays",
        "root": None,
        "requested_session": args.replay_session or None,
        "max_sessions": limit,
        "selected": [s.id for s in scenarios],
        "defaulted_to_replays": not args.replays and not args.replay_session,
    }


def estimated_main_calls(scenarios: list[Scenario]) -> int:
    return sum(
        sum(len(s.questions.get(c, [])) for c in s.checkpoints if c <= s.turns) * len(ARMS)
        for s in scenarios
    )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        scenarios, selection = select_scenarios(args)
    except SelectionError as exc:
        raise SystemExit(f"LC13 selection error: {exc}") from None

    if args.pm_ablation and args.no_main:
        raise SystemExit("LC13: --pm-ablation requires main LLM calls (omit --no-main)")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    source_kind = selection["source_kind"]
    if source_kind == "replays":
        write_manifest(OUT_DIR / "session_manifest.json")
    default_name = (
        f"results_{args.analyzer}.json"
        if source_kind == "replays"
        else f"results_generated_{args.analyzer}.json"
    )
    out_path = Path(args.out) if args.out else OUT_DIR / default_name

    done_ids: set[str] = set()
    results: list[dict] = []
    if args.resume and Path(args.resume).is_file():
        data = json.loads(Path(args.resume).read_text(encoding="utf-8"))
        results = data.get("sessions", [])
        done_ids = {s["session_id"] for s in results}

    meta = RunMeta(
        memora_revision=_revision(),
        main_model=settings().main_model,
        main_provider=settings().main_provider,
        token_budget=args.token_budget,
        analyzer_mode=args.analyzer,
        progress_memory_enabled_for_cd=True,
        started_at=datetime.now(timezone.utc).isoformat(),
        source_kind=source_kind,
        selection=selection,
        main_llm_path={
            "enabled": not args.no_main,
            "path": "lc13 native chat messages (ollama)",
            **lc13_generation_ollama_params(),
        },
        pm_gate_config=asdict(pm_config_for_eval()),
        checkpoint_policy={
            "pm_recovery_checkpoint": PM_RECOVERY_CHECKPOINT,
            "harness_extra_checkpoints": list(
                harness_extra_checkpoints(scenarios[0].turns, scenarios[0].id)
            )
            if scenarios
            else [],
        },
    )

    if args.pm_ablation:
        main_call = make_main_call(ollama_provider_for_lc13_eval())
        ablation = [
            run_pm_ablation_diagnostic(
                sc,
                analyzer_mode=args.analyzer,
                token_budget=args.token_budget,
                main_call=main_call,
            )
            for sc in scenarios
        ]
        out_path = Path(args.out) if args.out else OUT_DIR / f"pm_ablation_{args.analyzer}.json"
        out_path.write_text(
            json.dumps({"selection": selection, "ablation": ablation}, indent=2),
            encoding="utf-8",
        )
        print(f"Wrote PM ablation diagnostic to {out_path} ({sum(a.get('n_calls', 0) for a in ablation)} main calls)")
        return

    kinds = sorted({s.source for s in scenarios})
    print(
        f"LC13 source={source_kind} ({', '.join(kinds)}); selected {len(scenarios)} session(s): "
        f"{', '.join(selection['selected'])}"
    )
    if selection.get("defaulted_to_replays"):
        print("  (no source flag given: defaulted to labelled replays; use --generated for generated sessions)")
    print(f"Estimated main-LLM calls if not --no-main: {estimated_main_calls(scenarios)}")

    def write_report() -> dict:
        report = {
            "meta": asdict(meta),
            "real_world_data": REAL_DATA_NOTE,
            "sessions": results,
            "aggregate": aggregate_report(results),
        }
        report["integrity"] = {"problems": validate_report(report)}
        report["integrity"]["ok"] = not report["integrity"]["problems"]
        report["integrity"]["validity_warnings"] = validity_warnings(results)[0]
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    for sc in scenarios:
        if sc.id in done_ids:
            continue
        print(f"Running {sc.id} [{sc.source}] ({sc.turns} turns, analyzer={args.analyzer})...")
        t0 = time.perf_counter()
        results.append(
            run_session(
                sc,
                analyzer_mode=args.analyzer,
                run_main=not args.no_main,
                token_budget=args.token_budget,
            )
        )
        print(f"  done in {time.perf_counter() - t0:.1f}s")
        write_report()  # persist after every session

    report = write_report()
    print(f"Wrote {out_path}")
    print(f"Integrity: {'ok' if report['integrity']['ok'] else report['integrity']['problems']}")
    for w in report["integrity"]["validity_warnings"]:
        print(f"VALIDITY WARNING: {w}")
    print(json.dumps(report["aggregate"], indent=2))


if __name__ == "__main__":
    main()
