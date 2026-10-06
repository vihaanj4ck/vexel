"""Generate long Ollama conversations with separate ground-truth ledger.

    python -m build_memora_context_management_system.backend.eval.lc13_generator --sessions 1
    python -m build_memora_context_management_system.backend.eval.lc13_generator --scenario gen_backend_migration --turns 75

Artifacts: %TEMP%/memora_lc13_generated/<session_id>/
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.engine import context_items_prompt
from build_memora_context_management_system.backend.eval.lc13_gen_definitions import (
    BLUEPRINTS,
    GenScenarioBlueprint,
    ScheduledEvent,
    blueprint_by_id,
    default_checkpoints,
)
from build_memora_context_management_system.backend.eval.lc13_gen_questions import questions_by_checkpoint
from build_memora_context_management_system.backend.eval.lc13_ledger import GroundTruthLedger
from build_memora_context_management_system.backend.eval.lc13_load_generated import (
    GENERATED_ROOT,
    scenario_from_generated_dir,
)
from build_memora_context_management_system.backend.eval.lc13_harness import (
    DEFAULT_TOKEN_BUDGET,
    run_session,
)
from build_memora_context_management_system.backend.eval.lc13_arms import window_items
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.optimizer import tokens
from build_memora_context_management_system.backend.eval.lc13_gen_ollama import (
    invoke_lc13_main_llm,
    lc13_chat_messages,
    lc13_generation_ollama_params,
    ollama_provider_for_lc13_generation,
)
from build_memora_context_management_system.backend.provider import OllamaProvider

GEN_DIR = GENERATED_ROOT  # single source of truth shared with the evaluation harness

NOISE_USER = [
    "Can you add type hints to the helper in utils/format.py?",
    "Run the linter and fix any import-order issues.",
    "Why is this endpoint returning 422 intermittently?",
    "Please add a unit test around the date parsing edge case.",
    "Rename the internal helper parse_row to parse_task_row.",
]
NOISE_TOOL = [
    "pytest: 14 passed in 2.3s",
    "ruff: All checks passed",
    "Traceback (most recent call last):\n  File \"app/worker.py\", line 88\nKeyError: 'batch_id'",
]


def _event_map(bp: GenScenarioBlueprint) -> dict[int, ScheduledEvent]:
    return {e.turn: e for e in bp.events}


def _generate_message(
    provider: OllamaProvider,
    bp: GenScenarioBlueprint,
    history: list[ContextItem],
    role: str,
    goal: str,
    *,
    fallback: str | None = None,
    max_attempts: int = 3,
) -> tuple[str, dict]:
    meta: dict = {}
    text = ""
    for attempt in range(max_attempts):
        messages = lc13_chat_messages(bp, history, role, goal)
        text, status, usage, _, latency = invoke_lc13_main_llm(provider, messages)
        meta = {
            "status": status,
            "latency_ms": latency,
            "input_tokens": usage.input_tokens if usage else None,
            "output_tokens": usage.output_tokens if usage else None,
            "attempts": attempt + 1,
        }
        cleaned = (text or "").strip()
        if cleaned and cleaned != "(no response)":
            return cleaned, meta
        if attempt + 1 < max_attempts:
            time.sleep(0.5 * (attempt + 1))
    if fallback:
        meta["fallback"] = True
        return fallback.strip(), meta
    return "(no response)", meta


def _apply_event(ledger: GroundTruthLedger, ev: ScheduledEvent) -> None:
    if ev.event_id == "hypothesis_race" or ev.event_id == "wrong_fix":
        ledger.record_failure(ev.turn, ev.ledger_value, "abandoned")
    ledger.apply(
        event_id=ev.event_id,
        turn=ev.turn,
        key=ev.ledger_key,
        value=ev.ledger_value,
        status=ev.status,
        previous=ev.previous,
        reason=ev.reason,
        invalidate=ev.invalidate,
    )


def generate_session(
    bp: GenScenarioBlueprint,
    turns: int,
    provider: OllamaProvider | None,
    *,
    dry_run: bool = False,
) -> dict:
    rng = random.Random(hash(bp.id) % 2**31)
    ledger = GroundTruthLedger()
    events = _event_map(bp)
    system = ContextItem(id="sys-1", role="system", content=bp.system)
    history: list[ContextItem] = []
    transcript: list[dict] = []
    gen_stats = {"ollama_calls": 0, "main_input_tokens": 0, "main_output_tokens": 0, "latency_ms": 0.0}

    for n in range(1, turns + 1):
        turn_rec: dict = {"turn": n, "items": []}
        if n in events:
            ev = events[n]
            user_goal = ev.user_goal
            asst_goal = ev.assistant_goal
            if dry_run or provider is None:
                user_text = f"[user turn {n}] {user_goal[:200]}"
                asst_text = f"[assistant turn {n}] {asst_goal[:200]}"
            else:
                user_text, _ = _generate_message(
                    provider,
                    bp,
                    history,
                    "user",
                    user_goal,
                    fallback=user_goal,
                )
                gen_stats["ollama_calls"] += 1
                u_item = ContextItem(id=f"u-{n}", role="user", content=user_text, step=n)
                asst_text, meta = _generate_message(
                    provider,
                    bp,
                    history + [u_item],
                    "assistant",
                    asst_goal,
                    fallback=asst_goal,
                )
                gen_stats["ollama_calls"] += 1
                gen_stats["latency_ms"] += meta.get("latency_ms") or 0
                gen_stats["main_input_tokens"] += meta.get("input_tokens") or 0
                gen_stats["main_output_tokens"] += meta.get("output_tokens") or 0
            _apply_event(ledger, ev)
        else:
            user_text = NOISE_USER[rng.randrange(len(NOISE_USER))] + f" (turn {n})"
            if dry_run or provider is None:
                asst_text = NOISE_TOOL[rng.randrange(len(NOISE_TOOL))] + " — " + " ".join(
                    ["Review the change in small steps."] * 4
                )
            else:
                asst_text, meta = _generate_message(
                    provider,
                    bp,
                    history,
                    "assistant",
                    "Respond helpfully to the user's engineering question; "
                    "include concrete next steps.",
                    fallback=(
                        "Let's keep iterating: run tests locally, capture logs, "
                        "and open a small PR once green."
                    ),
                )
                gen_stats["ollama_calls"] += 1
                gen_stats["latency_ms"] += meta.get("latency_ms") or 0

        u = ContextItem(id=f"u-{n}", role="user", content=user_text[:12000], step=n)
        a = ContextItem(id=f"a-{n}", role="assistant", content=asst_text[:12000], step=n)
        turn_rec["items"].append({"id": u.id, "role": u.role, "content": u.content, "step": n})
        turn_rec["items"].append({"id": a.id, "role": a.role, "content": a.content, "step": n})
        history.extend([u, a])
        if n % 4 == 0:
            tool = ContextItem(
                id=f"t-{n}",
                role="tool",
                content=NOISE_TOOL[rng.randrange(len(NOISE_TOOL))],
                step=n,
                kind="observation",
            )
            turn_rec["items"].append(
                {"id": tool.id, "role": "tool", "content": tool.content, "step": n, "kind": "observation"}
            )
            history.append(tool)
        transcript.append(turn_rec)

    checkpoints = default_checkpoints(turns)
    cp_meta = []
    for cp in checkpoints:
        hist_to_cp = [i for row in transcript[:cp] for i in row["items"]]
        item_objs = [
            ContextItem(
                id=i["id"],
                role=i["role"],
                content=i["content"],
                step=i["step"],
                kind=i.get("kind", "message"),
            )
            for i in hist_to_cp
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

    return {
        "session_id": bp.id,
        "source": "ollama_generated_replay",
        "category": bp.category,
        "description": bp.description,
        "turns": turns,
        "system": bp.system,
        "transcript": transcript,
        "ground_truth": ledger.to_dict(),
        "checkpoints": cp_meta,
        "evaluation_questions": questions_by_checkpoint(ledger, checkpoints),
        "generation_stats": gen_stats,
    }


def save_session_bundle(data: dict, root: Path) -> Path:
    sid = data["session_id"]
    out = root / sid
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "scenario": sid,
        "source": data["source"],
        "model": settings().main_model,
        "ollama_base_url": settings().ollama_base_url,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "turn_count": data["turns"],
        "generation_stats": data.get("generation_stats"),
        "lc13_generation_ollama": lc13_generation_ollama_params(),
    }
    (out / "session.json").write_text(json.dumps({**data, "status": "complete"}, indent=2), encoding="utf-8")
    (out / "transcript.json").write_text(json.dumps(data["transcript"], indent=2), encoding="utf-8")
    (out / "ground_truth.json").write_text(json.dumps(data["ground_truth"], indent=2), encoding="utf-8")
    (out / "checkpoints.json").write_text(json.dumps(data["checkpoints"], indent=2), encoding="utf-8")
    (out / "evaluation_questions.json").write_text(
        json.dumps(data["evaluation_questions"], indent=2), encoding="utf-8"
    )
    (out / "generation_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="LC13 Ollama conversation generator")
    parser.add_argument("--sessions", type=int, default=1, help="Number of scenarios to generate")
    parser.add_argument("--scenario", type=str, default="", help="Single blueprint id")
    parser.add_argument("--turns", type=int, default=0, help="Override turn count")
    parser.add_argument("--dry-run", action="store_true", help="No Ollama calls")
    parser.add_argument("--eval", action="store_true", help="Run LC13 arms after generation")
    parser.add_argument("--analyzer", choices=["oracle", "gemini", "ollama"], default="gemini")
    parser.add_argument("--out", type=str, default=str(GEN_DIR))
    args = parser.parse_args()

    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)

    if args.scenario:
        bps = [blueprint_by_id(args.scenario)]
        if bps[0] is None:
            raise SystemExit(f"Unknown scenario {args.scenario}")
    else:
        bps = list(BLUEPRINTS[: max(1, min(args.sessions, len(BLUEPRINTS)))])

    provider = None if args.dry_run else ollama_provider_for_lc13_generation()
    for bp in bps:
        out_dir = root / bp.id
        if (out_dir / "session.json").is_file():
            print(f"Skip {bp.id} (already exists)")
            continue
        n_turns = args.turns or bp.default_turns
        if n_turns < 60:
            print(f"Warning: {n_turns} turns < 60 target")
        print(f"Generating {bp.id} ({n_turns} turns, dry_run={args.dry_run})...")
        t0 = time.perf_counter()
        data = generate_session(bp, n_turns, provider, dry_run=args.dry_run)
        path = save_session_bundle(data, root)
        print(f"  saved {path} in {time.perf_counter() - t0:.1f}s, ollama_calls={data['generation_stats']['ollama_calls']}")

        if args.eval:
            sc = scenario_from_generated_dir(path)
            print(f"  evaluating {sc.id} analyzer={args.analyzer}...")
            res = run_session(
                sc,
                analyzer_mode=args.analyzer,
                run_main=not args.dry_run,
                token_budget=DEFAULT_TOKEN_BUDGET,
            )
            eval_path = path / f"eval_{args.analyzer}.json"
            eval_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(f"  wrote {eval_path}")


if __name__ == "__main__":
    main()
