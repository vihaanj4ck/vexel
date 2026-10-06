"""Eval-only Ollama request shape for LC13 conversation generation.

Production /demo chat uses OllamaProvider(settings(), "main") with a single
user message built from context_items_prompt (role: text lines) and default
max_tokens=512 plus config reasoning_effort (typically low).

LC13 generation uses the same token/reasoning budget as demo, native chat
roles, a smaller history window, and a longer HTTP timeout for local runs.
"""

from __future__ import annotations

import logging
import time

from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.eval.lc13_gen_definitions import (
    GenScenarioBlueprint,
)
from build_memora_context_management_system.backend.eval.lc13_arms import window_items
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.provider import (
    OllamaProvider,
    ProviderFailure,
    ProviderResult,
    safe_failure_category,
)

# Match working /demo Ollama generation limits for gpt-oss:20b (see provider.py).
LC13_GEN_MAX_TOKENS = 512
LC13_GEN_REASONING_EFFORT = "low"
LC13_GEN_TIMEOUT_MS = 120_000
LC13_GEN_HISTORY_ITEMS = 10


def ollama_provider_for_lc13_generation() -> OllamaProvider:
    return OllamaProvider(
        settings(),
        "main",
        request_max_tokens=LC13_GEN_MAX_TOKENS,
        request_reasoning_effort=LC13_GEN_REASONING_EFFORT,
        request_timeout_ms=LC13_GEN_TIMEOUT_MS,
    )


def lc13_generation_ollama_params() -> dict[str, int | str | bool]:
    return {
        "model": settings().main_model,
        "source": "ollama_generated_replay",
        "max_tokens": LC13_GEN_MAX_TOKENS,
        "reasoning_effort": LC13_GEN_REASONING_EFFORT,
        "reasoning_effort_omitted_from_request": False,
        "timeout_ms": LC13_GEN_TIMEOUT_MS,
        "history_window_items": LC13_GEN_HISTORY_ITEMS,
        "chat_message_format": "native_roles",
    }


def lc13_chat_messages(
    bp: GenScenarioBlueprint,
    history: list[ContextItem],
    role: str,
    goal: str,
) -> list[dict[str, str]]:
    """Demo-like thread with native roles; final user line is the turn cue."""
    system = ContextItem(id="sys-1", role="system", content=bp.system)
    recent = window_items(system, history, [])[-LC13_GEN_HISTORY_ITEMS:]
    messages: list[dict[str, str]] = []
    for item in recent:
        if item.role == "system":
            messages.append({"role": "system", "content": item.content})
        elif item.role == "user":
            messages.append({"role": "user", "content": item.content})
        elif item.role == "assistant":
            messages.append({"role": "assistant", "content": item.content})
        elif item.role == "tool":
            messages.append(
                {
                    "role": "user",
                    "content": f"Tool output:\n{item.content[:4000]}",
                }
            )
    word_cap = 120 if role == "user" else 200
    messages.append(
        {
            "role": "user",
            "content": (
                f"Continue this engineering chat as the {role}. "
                f"{goal} "
                f"Reply with only the next {role} message (at most {word_cap} words). "
                "No role prefixes or meta commentary."
            ),
        }
    )
    return messages


def invoke_lc13_main_llm(
    provider: OllamaProvider,
    messages: list[dict[str, str]],
) -> tuple[
    str | None,
    str,
    ProviderResult | None,
    dict[str, str | int | float | None] | None,
    float,
]:
    """Same return shape as invoke_main_llm; uses native chat messages."""
    started = time.perf_counter_ns()
    answer = None
    main_usage = None
    main_diagnostic = None
    status = "success"
    try:
        reply = provider.complete_chat_messages(messages)
        answer = reply.text
        main_usage = reply
    except ProviderFailure as e:
        # A handled provider failure is an expected eval outcome, not a crash:
        # no logging.exception (it would be rewritten to "internal_error").
        status = f"failed:{safe_failure_category(e.category)}"
        logging.warning("lc13 main call %s", status)
        main_usage = e.usage
        main_diagnostic = e.diagnostic.to_dict() if e.diagnostic else None
    latency = round((time.perf_counter_ns() - started) / 1_000_000, 4)
    return answer, status, main_usage, main_diagnostic, latency
