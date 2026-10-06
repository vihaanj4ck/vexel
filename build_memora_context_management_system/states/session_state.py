import reflex as rx
import asyncio
import logging
import time
from typing import Any
from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.engine import cost
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.optimizer import AnalyzerBudget, optimize, redact
from build_memora_context_management_system.backend.provider import (
    ProviderFailure,
    analyzer_llm_provider,
    main_llm_provider,
    safe_failure_category,
)


class SessionState(rx.State):
    running: bool = False
    has_result: bool = False
    answer: str = ""
    error: str = ""
    model: str = settings().main_model
    optimization_status: str = ""
    before_tokens: str = ""
    after_tokens: str = ""
    analyzer_calls: str = ""
    input_tokens: str = ""
    output_tokens: str = ""
    estimated_cost: str = ""
    elapsed: str = ""
    decisions: list[dict[str, str]] = []

    @rx.event(background=True)
    async def submit_session(self, form_data: dict[str, Any]):
        key = str(form_data.get("api_key", "")).strip()
        task = str(form_data.get("task", "")).strip()
        async with self:
            if self.running:
                return
            self.error = ""
            self.answer = ""
            self.has_result = False
            if not key or not task:
                self.error = "Enter both a task and a Gemini API key."
                return
            if len(task) > 12000 or len(key) > 512:
                self.error = "Task or key exceeds the allowed length."
                return
            self.running = True
        try:
            config = settings()
            provider = main_llm_provider(config)
            started = time.perf_counter_ns()
            item = ContextItem(id="task", role="user", content=task)
            result = await asyncio.to_thread(
                optimize,
                [item],
                config,
                AnalyzerBudget(),
                analyzer_llm_provider(config),
                key,
            )
            prompt = "\n".join(
                f"{entry.role}: {entry.content}" for entry in result.items
            )
            reply = await asyncio.to_thread(provider.complete, prompt, key)
            elapsed = (time.perf_counter_ns() - started) / 1_000_000
            main_price = (
                cost(reply.input_tokens, reply.output_tokens, config)
                if reply.usage_complete
                else None
            )
            analyzer_price = result.analyzer_cost_usd
            price = (
                round(main_price + (analyzer_price or 0), 8)
                if main_price is not None
                and (not result.analyzer_calls or analyzer_price is not None)
                else None
            )
            decisions = [
                {
                    "action": d.action,
                    "reason": d.reason,
                    "tokens": f"{d.original_tokens} → {d.resulting_tokens}",
                }
                for d in result.decisions
            ]
            async with self:
                self.answer = redact(reply.text)
                self.model = config.main_model
                self.optimization_status = result.status
                self.before_tokens = str(result.before_tokens)
                self.after_tokens = str(result.after_tokens)
                self.analyzer_calls = str(result.analyzer_calls)
                self.input_tokens = str(reply.input_tokens)
                self.output_tokens = str(reply.output_tokens)
                self.estimated_cost = (
                    f"${price:.6f}" if price is not None else "Not configured"
                )
                self.elapsed = f"{elapsed:.1f} ms"
                self.decisions = decisions
                self.has_result = True
        except ProviderFailure as e:
            logging.exception("Unexpected error")
            category = safe_failure_category(e.category)
            logging.warning("Gemini request failed: %s", category)
            async with self:
                self.error = (
                    f"Gemini unavailable ({category}). No answer was generated."
                )
        except Exception as e:
            # Never log exception text or traceback for request-scoped credentials.
            logging.exception("Unexpected error")
            logging.error("Session request failed: %s", type(e).__name__)
            async with self:
                self.error = "Request unavailable. No answer was generated."
        finally:
            key = ""
            async with self:
                self.running = False
