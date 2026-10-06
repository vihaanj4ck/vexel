"""Main-LLM call path for LC13 *evaluation* answers (eval-only).

Reuses the validated LC13 Ollama path (``lc13_gen_ollama``): native role messages,
max_tokens=512, reasoning_effort=low, timeout=120000 ms. Production chat keeps its
own flat-prompt call; nothing here is imported by the API.

The arm definitions (A/B/C/D) are untouched: each arm still produces the same
``ContextItem`` list. This module only changes how those items are *transported*
to the model (role messages instead of one flat string).
"""

from __future__ import annotations

from typing import Callable

from build_memora_context_management_system.backend.eval.lc13_arms import (
    EVAL_INSTRUCTION,
)
from build_memora_context_management_system.backend.eval.lc13_gen_ollama import (
    invoke_lc13_main_llm,
    ollama_provider_for_lc13_generation,
)
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.provider import OllamaProvider

EVAL_QUESTION_ITEM_ID = "eval-q"

# (answer, status, ProviderResult|None, diagnostic|None, latency_ms)
MainCall = Callable[[list[dict[str, str]]], tuple]


def ollama_provider_for_lc13_eval() -> OllamaProvider:
    """Same eval-only request shape as generation (512 / low / 120 s)."""
    return ollama_provider_for_lc13_generation()


def arm_messages(items: list[ContextItem], question: str) -> list[dict[str, str]]:
    """Native chat messages for one arm's prompt items plus the question.

    * the arm's own copy of the question (id ``eval-q``) is replaced by the final
      user message so the question is asked exactly once;
    * ``tool`` items become ``user`` "Tool output" messages;
    * consecutive messages with the same role are merged (strict chat templates).
    """
    messages: list[dict[str, str]] = []

    def push(role: str, content: str) -> None:
        if messages and messages[-1]["role"] == role:
            messages[-1]["content"] += "\n\n" + content
        else:
            messages.append({"role": role, "content": content})

    for item in items:
        if item.id == EVAL_QUESTION_ITEM_ID:
            continue
        if item.role in ("system", "developer"):
            push("system", item.content)
        elif item.role == "user":
            push("user", item.content)
        elif item.role == "assistant":
            push("assistant", item.content)
        elif item.role == "tool":
            push("user", f"Tool output:\n{item.content}")
    push("user", f"{question}\n\n{EVAL_INSTRUCTION}")
    return messages


def make_main_call(provider: OllamaProvider) -> MainCall:
    return lambda messages: invoke_lc13_main_llm(provider, messages)
