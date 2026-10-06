"""Eval-only smoke test: two real LC13 Ollama assistant turns before full generation.

    python -m build_memora_context_management_system.backend.eval.lc13_smoke
"""

from __future__ import annotations

from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.eval.lc13_gen_definitions import (
    blueprint_by_id,
)
from build_memora_context_management_system.backend.eval.lc13_gen_ollama import (
    invoke_lc13_main_llm,
    lc13_chat_messages,
    lc13_generation_ollama_params,
    ollama_provider_for_lc13_generation,
)
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.provider import ProviderResult

USER_TURN_1 = (
    "I'm building a backend API. We initially planned MongoDB. "
    "What should I consider before implementing it?"
)
USER_TURN_2 = (
    "We decided to move to Supabase instead. "
    "What should I update in the backend design?"
)

ASSISTANT_GOAL_1 = (
    "Answer the user's question about what to consider before implementing MongoDB."
)
ASSISTANT_GOAL_2 = (
    "Answer the user's question about updating the backend design after choosing Supabase."
)


def run_lc13_ollama_smoke() -> bool:
    """Run two assistant turns; return True only if both responses are non-empty."""
    bp = blueprint_by_id("gen_backend_migration")
    if bp is None:
        raise RuntimeError("gen_backend_migration blueprint missing")
    provider = ollama_provider_for_lc13_generation()
    cfg = settings()
    params = lc13_generation_ollama_params()
    history: list[ContextItem] = []
    ok = True

    for turn, (user_text, goal) in enumerate(
        [(USER_TURN_1, ASSISTANT_GOAL_1), (USER_TURN_2, ASSISTANT_GOAL_2)],
        start=1,
    ):
        u = ContextItem(id=f"smoke-u-{turn}", role="user", content=user_text, step=turn)
        history.append(u)
        messages = lc13_chat_messages(bp, history, "assistant", goal)
        text, status, usage, _, latency_ms = invoke_lc13_main_llm(provider, messages)
        non_empty = bool((text or "").strip())
        ok = ok and non_empty and status == "success"
        finish = usage.finish_reason if usage else None
        print(f"--- turn {turn} ---")
        print(f"non_empty: {non_empty}")
        print(f"status: {status}")
        print(f"text: {text or ''}")
        print(f"finish_reason: {finish}")
        if usage:
            print(
                f"tokens: in={usage.input_tokens} out={usage.output_tokens} "
                f"total={usage.total_tokens}"
            )
        else:
            print("tokens: (unavailable)")
        print(f"latency_ms: {latency_ms}")
        print(f"provider: {cfg.main_provider} model: {cfg.main_model}")
        print(f"lc13_params: {params}")
        if not non_empty or status != "success":
            continue
        a = ContextItem(
            id=f"smoke-a-{turn}",
            role="assistant",
            content=(text or "").strip(),
            step=turn,
        )
        history.append(a)

    return ok


def main() -> None:
    raise SystemExit(0 if run_lc13_ollama_smoke() else 1)


if __name__ == "__main__":
    main()
