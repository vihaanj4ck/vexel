"""Run short live PM validation (PM ON only, real Gemini analyzer).

    python -m build_memora_context_management_system.backend.eval.product_validation.run_short_live
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from build_memora_context_management_system.backend.config import load_local_env, settings
from build_memora_context_management_system.backend.eval.product_validation.grading import (
    grade_recovery_turns,
    visible_facts,
)
from build_memora_context_management_system.backend.eval.product_validation.ground_truth import (
    RECOVERY_QUESTIONS,
)
from build_memora_context_management_system.backend.eval.product_validation.harness import (
    DEFAULT_MODEL,
    DEFAULT_PORT,
    OUTPUT_DIR,
    _HttpTransport,
    ollama_model_available,
    require_untruncated_context,
    run_config,
    start_api_server,
    wait_for_health,
)
from build_memora_context_management_system.backend.eval.product_validation.http_client import (
    MemoraHttpClient,
)
from build_memora_context_management_system.backend.eval.product_validation.replay import (
    build_items,
    replay_conversation,
)
from build_memora_context_management_system.backend.eval.product_validation.scenario_short_live_v2 import (
    EXACT_PORT_TURN,
    RECOVERY_TURN_NUMBERS,
    SCENARIO_ID,
    USER_TURNS,
    recovery_facts_outside_window,
)
from build_memora_context_management_system.backend.eval.product_validation.telemetry import (
    TurnTelemetry,
    aggregate_turns,
    body_has_progress_memory,
    pm_analysis_observability,
    pm_observability_from_row,
)
from build_memora_context_management_system.backend.progress_memory import (
    progress_memory_config,
)


def _pm(body: dict[str, Any]) -> dict[str, Any]:
    return body.get("progress_memory") or {}


def _injected_keys(body: dict[str, Any]) -> list[str]:
    return list((_pm(body).get("retrieval") or {}).get("keys") or [])


def _injected_memory_text(body: dict[str, Any]) -> str:
    retrieval = _pm(body).get("retrieval") or {}
    text = retrieval.get("injected_text")
    if isinstance(text, str) and text.strip():
        return text
    return ""


def _analysis_diag(body: dict[str, Any]) -> dict[str, Any]:
    analysis = _pm(body).get("analysis") or {}
    econ = analysis.get("economics") or {}
    compaction = _pm(body).get("compaction") or {}
    return {
        "attempted": analysis.get("attempted"),
        "status": analysis.get("status"),
        "skip_reason": analysis.get("skip_reason"),
        "trigger": analysis.get("trigger"),
        "worth_analyzing": analysis.get("worth_analyzing"),
        "worth_excerpt": analysis.get("worth_excerpt"),
        "worth_compaction": analysis.get("worth_compaction"),
        "scheduler_decision": analysis.get("scheduler_decision"),
        "compaction_decision": compaction.get("decision"),
        "batch_items": analysis.get("batch_items"),
        "batch_full_items": analysis.get("batch_full_items"),
        "accept_call": econ.get("accept_call"),
        "accept_excerpt": econ.get("accept_excerpt"),
        "accept_full_view": econ.get("accept_full_view"),
        "estimated_cost": econ.get("estimated_cost"),
        "excerpt_call_cost": econ.get("excerpt_call_cost"),
        "projected_savings": econ.get("projected_savings"),
        "projected_net_savings": econ.get("projected_net_savings"),
        "covered_items": analysis.get("covered_items"),
        "covered_rejected": analysis.get("covered_rejected"),
        "analyzer_in": analysis.get("input_tokens"),
        "analyzer_out": analysis.get("output_tokens"),
        "compaction_applied": compaction.get("applied"),
        "compacted_items": compaction.get("compacted_items"),
        "compacted_ids": compaction.get("compacted_ids"),
        "kept_raw": compaction.get("kept_raw"),
        "injected_keys": _injected_keys(body),
        "injected_tokens": (_pm(body).get("retrieval") or {}).get("injected_tokens"),
        **pm_analysis_observability(analysis),
    }


def _analyze_turns(rows: list[TurnTelemetry], bodies: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_main = 0
    sent_main = 0
    analyzer_in = analyzer_out = analyzer_total = 0
    injection_sum = 0
    compacted_replies = 0
    covered_accepted = 0
    covered_rejected = 0
    gemini_attempts = 0
    gemini_applied = 0
    gemini_failed: list[dict[str, str]] = []
    skipped_uneconomical = 0
    per_turn: list[dict[str, Any]] = []
    cum_net = 0
    first_positive_turn: int | None = None

    for row, body in zip(rows, bodies):
        pruned = row.input_tokens_pruned or 0
        sent = row.prompt_tokens_sent
        baseline_main += pruned
        sent_main += sent
        main_delta = pruned - sent
        analyzer_in += row.pm_analyzer_input
        analyzer_out += row.pm_analyzer_output
        analyzer_total += row.pm_analyzer_total
        injection_sum += row.pm_injected_tokens
        turn_net = main_delta - row.pm_analyzer_total
        cum_net += turn_net
        if first_positive_turn is None and cum_net > 0:
            first_positive_turn = row.turn

        diag = _analysis_diag(body)
        if not body_has_progress_memory(body):
            diag.update(pm_observability_from_row(row))
        if row.pm_analysis_status and "uneconomical" in str(row.pm_analysis_status):
            skipped_uneconomical += 1
        if row.pm_skip_reason and "uneconomical" in str(row.pm_skip_reason):
            skipped_uneconomical += 1

        if row.pm_compaction_applied:
            compacted_replies += int(diag.get("compacted_items") or 0)

        covered_accepted += row.pm_covered_item_count or 0
        analysis = _pm(body).get("analysis") or {}
        if analysis.get("attempted"):
            gemini_attempts += 1
        if analysis.get("status") == "applied":
            gemini_applied += 1
        if str(analysis.get("status", "")).startswith("failed:"):
            gemini_failed.append(
                {"turn": row.turn, "status": str(analysis.get("status", ""))[:80]}
            )
        covered_rejected += int(analysis.get("covered_rejected") or 0)

        per_turn.append(
            {
                "turn": row.turn,
                "recovery_id": row.recovery_id,
                "main_pruned": pruned,
                "main_sent": sent,
                "main_delta": main_delta,
                "analyzer_total": row.pm_analyzer_total,
                "turn_net": turn_net,
                "cum_net": cum_net,
                "pm_analysis_status": row.pm_analysis_status,
                **diag,
            }
        )

    main_removed = baseline_main - sent_main
    return {
        "baseline_main_prompt_tokens": baseline_main,
        "compacted_main_prompt_tokens": sent_main,
        "main_prompt_tokens_removed": main_removed,
        "pm_analyzer_input": analyzer_in,
        "pm_analyzer_output": analyzer_out,
        "pm_analyzer_total": analyzer_total,
        "memory_injection_tokens_sum": injection_sum,
        "accounting_note": (
            "main_removed = sum(pruned) - sum(prompt_tokens_sent); injection is "
            "already inside prompt_tokens_sent. net = main_removed - analyzer_total."
        ),
        "net_main_minus_analyzer": main_removed - analyzer_total,
        "net_savings_breakdown": {
            "main_prompt_tokens_removed": main_removed,
            "pm_analyzer_total": analyzer_total,
            "memory_injection_tokens_sum_note": (
                "injection is included in compacted_main_prompt_tokens, not subtracted again"
            ),
        },
        "first_turn_cumulative_net_positive": first_positive_turn,
        "compaction_turns": sum(1 for r in rows if r.pm_compaction_applied),
        "compacted_reply_count": compacted_replies,
        "accepted_covered_items_cumulative": covered_accepted,
        "covered_rejected_cumulative": covered_rejected,
        "gemini_attempts": gemini_attempts,
        "gemini_applied": gemini_applied,
        "gemini_failures": gemini_failed,
        "uneconomical_skips_observed": skipped_uneconomical,
        "per_turn": per_turn,
    }


def _recovery_audit(
    rows: list[TurnTelemetry],
    bodies: list[dict[str, Any]],
    answers: dict[str, str | None],
    history: list[dict] | None,
) -> dict[str, Any]:
    graded = _grade(rows, answers, bodies)
    audits: list[dict[str, Any]] = []
    for q in RECOVERY_QUESTIONS:
        turn_n = RECOVERY_TURN_NUMBERS[q.id]
        row = next((r for r in rows if r.turn == turn_n), None)
        body = bodies[turn_n - 1] if turn_n <= len(bodies) else {}
        outside = recovery_facts_outside_window(turn_n)
        vf = row.visible_facts if row else []
        injected = _injected_keys(body)
        audits.append(
            {
                "question_id": q.id,
                "turn": turn_n,
                "outside_window": outside,
                "visible_facts_in_window": vf,
                "pm_injected": bool(row and row.pm_injected),
                "injected_keys": injected,
                "answer_preview": (row.answer_preview if row else "")[:200],
                "graded_passed": None,
                "recovery_kind": None,
            }
        )
    for a in audits:
        g = next(x for x in graded["questions"] if x["question_id"] == a["question_id"])
        a["graded_passed"] = g["passed"]
        a["recovery_kind"] = g.get("recovery_kind")
        a["missing"] = g.get("missing")
    return {"questions": audits, "pm_caused": graded.get("pm_caused"), "score": graded["score"]}


def _exact_port_audit(
    rows: list[TurnTelemetry], bodies: list[dict[str, Any]], answer: str | None
) -> dict[str, Any]:
    turn_n = EXACT_PORT_TURN
    row = next((r for r in rows if r.turn == turn_n), None)
    body = bodies[turn_n - 1] if turn_n <= len(bodies) else {}
    outside = recovery_facts_outside_window(turn_n)
    injected = _injected_keys(body)
    memory_text = _injected_memory_text(body)
    return {
        "turn": turn_n,
        "outside_window": outside,
        "visible_facts": row.visible_facts if row else [],
        "pm_injected": bool(row and row.pm_injected),
        "injected_keys": injected,
        "injected_mentions_9443": "9443" in memory_text,
        "answer_has_9443": bool(answer and re.search(r"\b9443\b", answer)),
        "answer_preview": (answer or row.answer_preview if row else "")[:200],
    }


def _grade(rows: list[TurnTelemetry], answers: dict[str, str | None], bodies: list[dict]) -> dict:
    enriched = []
    for row, body in zip(rows, bodies):
        ns = SimpleNamespace(**row.to_dict())
        ns.answer_outcome = row.answer_outcome
        ns.prompt_truncation_suspected = row.prompt_truncation_suspected
        ns.pm_injected_text = _injected_memory_text(body)
        enriched.append(ns)
    return grade_recovery_turns(answers, enriched)


class _CapturingTransport:
    def __init__(self, inner):
        self._inner = inner
        self.bodies: list[dict[str, Any]] = []

    def create_session(self, label: str):
        return self._inner.create_session(label)

    def chat(self, session_id: str, session_token: str, items: list[dict[str, Any]]):
        body = self._inner.chat(session_id, session_token, items)
        self.bodies.append(body)
        return body

    def session_alive(self, session_id: str, session_token: str) -> bool:
        return self._inner.session_alive(session_id, session_token)


def _sanitize_checkpoint_for_report(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("session_token", None)
    return data


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--analyze",
        type=Path,
        help="Re-report from an existing pm_on.json checkpoint (no LLM calls).",
    )
    parser.add_argument(
        "--controlled",
        action="store_true",
        help="Neutral assistant stubs in history (controlled PM recovery eval).",
    )
    args = parser.parse_args()

    load_local_env()
    cfg = progress_memory_config()
    s = settings()

    if args.analyze:
        cp = _sanitize_checkpoint_for_report(args.analyze)
        from build_memora_context_management_system.backend.eval.product_validation.checkpoint import (
            turns_from_checkpoint,
        )

        rows = turns_from_checkpoint(cp)
        bodies = [{}] * len(rows)
        metrics = _analyze_turns(rows, bodies)
        recovery = _recovery_audit(rows, bodies, cp.get("recovery_answers") or {}, cp.get("history"))
        exact = _exact_port_audit(
            rows,
            bodies,
            (cp.get("recovery_answers") or {}).get("exact_port"),
        )
        print(json.dumps({"metrics": metrics, "recovery": recovery, "exact_port": exact}, indent=2))
        return 0

    print("=== Preflight ===")
    print(f"scenario: {SCENARIO_ID} turns={len(USER_TURNS)} controlled={args.controlled}")
    print(f"main_model: {DEFAULT_MODEL} analyzer: {s.analyzer_model}")
    print(
        "PM harness parent env (API subprocess may differ):",
        {
            "pm_enabled": cfg.enabled,
            "compaction": cfg.compaction,
            "force_new_tokens": cfg.force_new_tokens,
            "window_items": cfg.window_items,
            "max_calls": cfg.max_calls_per_session,
            "roi_margin": cfg.roi_margin,
            "maintain_ratio": cfg.maintain_ratio,
        },
    )
    first_rec = min(RECOVERY_TURN_NUMBERS.values())
    print("recovery window proof:", recovery_facts_outside_window(first_rec))
    print("exact port turn:", EXACT_PORT_TURN, recovery_facts_outside_window(EXACT_PORT_TURN))

    if not ollama_model_available(DEFAULT_MODEL):
        print("FAIL: Ollama model not available", file=sys.stderr)
        return 2
    require_untruncated_context(DEFAULT_MODEL)

    run_id = uuid.uuid4().hex
    out_dir = OUTPUT_DIR / f"short_live_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "pm_on.json"
    log_path = out_dir / "pm_on.server.log"
    port = DEFAULT_PORT

    proc = start_api_server(True, port, log_path)
    client = MemoraHttpClient(f"http://127.0.0.1:{port}")
    try:
        wait_for_health(client, proc, log_path=log_path)
        print(f"API ready PM=ON at {out_dir}")
        pv_cfg = replace(run_config(True), neutral_assistant_replies=args.controlled)
        inner = _HttpTransport(client, pv_cfg)
        transport = _CapturingTransport(inner)
        run = replay_conversation(
            transport,
            USER_TURNS,
            pv_cfg,
            on_turn=lambda n, total: print(f"  turn {n}/{total}", flush=True),
            checkpoint_path=checkpoint,
            validation_run_id=run_id,
        )
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()

    rows = run.turns
    cp_safe = _sanitize_checkpoint_for_report(checkpoint) if checkpoint.exists() else {}
    metrics = _analyze_turns(rows, transport.bodies)
    recovery = _recovery_audit(
        rows, transport.bodies, run.recovery_answers, cp_safe.get("history")
    )
    exact = _exact_port_audit(
        rows,
        transport.bodies,
        run.recovery_answers.get("exact_port"),
    )

    effective_pm: dict[str, Any] = {}
    if transport.bodies:
        pm0 = _pm(transport.bodies[0])
        effective_pm = {
            "progress_memory_enabled": pm0.get("enabled"),
            "compaction_enabled": (pm0.get("compaction") or {}).get("enabled"),
            "pressure_sample": pm0.get("pressure"),
        }

    report = {
        "scenario_id": SCENARIO_ID,
        "turns": len(USER_TURNS),
        "fresh_session": True,
        "controlled_assistant_stubs": args.controlled,
        "validation_run_id": run_id,
        "artifacts_dir": str(out_dir),
        "main_model": DEFAULT_MODEL,
        "analyzer_model": s.analyzer_model,
        "effective_pm_runtime": effective_pm,
        "metrics": metrics,
        "recovery_audit": recovery,
        "exact_port_audit": exact,
        "errors": run.errors,
        "totals": aggregate_turns(rows).to_dict(),
    }
    report_path = out_dir / "short_live_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== Summary ===")
    print(
        json.dumps(
            {
                "scenario_id": SCENARIO_ID,
                "artifacts_dir": str(out_dir),
                "metrics": {
                    k: metrics[k]
                    for k in (
                        "net_main_minus_analyzer",
                        "compaction_turns",
                        "compacted_reply_count",
                        "gemini_applied",
                        "uneconomical_skips_observed",
                        "first_turn_cumulative_net_positive",
                    )
                },
                "recovery_score": recovery["score"],
                "pm_caused": recovery["pm_caused"],
            },
            indent=2,
        )
    )
    print(f"Saved: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
