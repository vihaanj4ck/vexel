"""Build main-LLM prompts for the four evaluation arms (fair, documented)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from build_memora_context_management_system.backend.engine import context_items_prompt
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.optimizer import (
    AnalyzerBudget,
    keep_all,
    optimize,
    tokens,
)
from build_memora_context_management_system.backend.config import Settings
from build_memora_context_management_system.backend.progress_memory import (
    ProgressMemoryConfig,
    ProgressMemoryStore,
    run_progress_memory,
)

WINDOW_ITEMS = 80
EVAL_INSTRUCTION = (
    "Answer the user's question using only the conversation and project memory "
    "above. Be concise and factual. If uncertain, say what is unknown."
)


@dataclass
class ArmPrompt:
    arm: str
    items: list[ContextItem]
    prompt: str
    input_tokens: int
    truncated: bool
    truncation_policy: str | None
    over_budget: bool
    pm_telemetry: dict | None = None


def _apply_token_cap(
    items: list[ContextItem], budget: int
) -> tuple[list[ContextItem], bool, str]:
    """Reproducible: drop oldest non-system messages until within budget."""
    if budget <= 0:
        return items, False, "no_budget_configured"
    out = list(items)
    changed = False
    while out and tokens(context_items_prompt(out)) > budget:
        drop = next((i for i, it in enumerate(out) if it.role != "system"), None)
        if drop is None:
            break
        out.pop(drop)
        changed = True
    over = tokens(context_items_prompt(out)) > budget if budget > 0 else False
    return out, changed, "drop_oldest_non_system"


def window_items(
    system: ContextItem | None, history: list[ContextItem], fresh: list[ContextItem]
) -> list[ContextItem]:
    room = max(WINDOW_ITEMS - (1 if system else 0) - len(fresh), 0)
    head = [system] if system else []
    return [*head, *history[-room:], *fresh]


def build_arm_prompts(
    *,
    arm: str,
    system: ContextItem | None,
    history: list[ContextItem],
    fresh: list[ContextItem],
    question: str,
    settings: Settings,
    token_budget: int,
    pm_store: ProgressMemoryStore | None,
    pm_cfg: ProgressMemoryConfig | None,
    session_id: str,
    analyzer_factory: Callable | None,
    clock: float,
    pm_enabled: bool = True,
) -> ArmPrompt:
    window = window_items(system, history, fresh)
    full = ([system] if system else []) + history + fresh
    q_item = ContextItem(id="eval-q", role="user", content=question, step=99_999)
    truncated = False
    policy = None
    pm_tele = None

    if arm == "A":
        base, truncated, policy = _apply_token_cap(full, token_budget)
        items = base + [q_item]
    elif arm == "B":
        opt = optimize(window, settings, AnalyzerBudget(), None, None)
        items = opt.items + [q_item]
    elif arm == "C":
        assert pm_store is not None and pm_cfg is not None
        if pm_enabled and analyzer_factory is not None:
            items, pm_tele = run_progress_memory(
                store=pm_store,
                session_id=session_id,
                items=window,
                prompt_items=window,
                current_tokens=sum(tokens(i.content) for i in window),
                cfg=pm_cfg,
                analyzer_factory=analyzer_factory,
                now=clock,
            )
        else:
            items = list(window)
        items = items + [q_item]
    elif arm == "D":
        assert pm_store is not None and pm_cfg is not None
        opt = optimize(window, settings, AnalyzerBudget(), None, None)
        if pm_enabled and analyzer_factory is not None:
            items, pm_tele = run_progress_memory(
                store=pm_store,
                session_id=session_id,
                items=window,
                prompt_items=opt.items,
                current_tokens=opt.after_tokens,
                cfg=pm_cfg,
                analyzer_factory=analyzer_factory,
                now=clock,
            )
        else:
            items = list(opt.items)
        items = items + [q_item]
    else:
        raise ValueError(arm)

    prompt_body = context_items_prompt(items)
    prompt = f"{prompt_body}\n\n{EVAL_INSTRUCTION}\nuser: {question}"
    inp = tokens(prompt)
    over = token_budget > 0 and inp > token_budget
    return ArmPrompt(
        arm=arm,
        items=items,
        prompt=prompt,
        input_tokens=inp,
        truncated=truncated,
        truncation_policy=policy if truncated else None,
        over_budget=over,
        pm_telemetry=pm_tele,
    )


def replay_turn_pm(
    *,
    window: list[ContextItem],
    arm: str,
    settings: Settings,
    pm_store: ProgressMemoryStore,
    pm_cfg: ProgressMemoryConfig,
    session_id: str,
    analyzer_factory: Callable,
    clock: float,
) -> dict | None:
    """Advance progress-memory state for one chat turn (no question)."""
    if arm == "C":
        _, tele = run_progress_memory(
            store=pm_store,
            session_id=session_id,
            items=window,
            prompt_items=window,
            current_tokens=sum(tokens(i.content) for i in window),
            cfg=pm_cfg,
            analyzer_factory=analyzer_factory,
            now=clock,
        )
        return tele
    if arm == "D":
        opt = optimize(window, settings, AnalyzerBudget(), None, None)
        _, tele = run_progress_memory(
            store=pm_store,
            session_id=session_id,
            items=window,
            prompt_items=opt.items,
            current_tokens=opt.after_tokens,
            cfg=pm_cfg,
            analyzer_factory=analyzer_factory,
            now=clock,
        )
        return tele
    return None
