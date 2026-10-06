import statistics
import time
from dataclasses import dataclass
from build_memora_context_management_system.backend.config import Settings, _redact_text
from build_memora_context_management_system.backend.correctness import evaluate_answer, unavailable
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.optimizer import AnalyzerBudget, optimize, redact, tokens
from build_memora_context_management_system.backend.provider import (
    LLMProvider,
    ProviderFailure,
    ProviderResult,
    GeminiProvider,
    OllamaProvider,
    safe_failure_category,
)
from build_memora_context_management_system.backend.storage import SessionStore, decision_event
import logging


TASKS = (
    (
        "null-config-crash",
        "Diagnose a missing application configuration value",
        "config/settings.py",
    ),
    (
        "auth-redirect-loop",
        "Find a login redirect loop after token expiration",
        "auth/session.ts",
    ),
    (
        "database-deadlock",
        "Identify a transaction ordering deadlock",
        "db/transactions.py",
    ),
    (
        "cache-staleness",
        "Investigate stale inventory cache entries",
        "cache/inventory.py",
    ),
    (
        "queue-retry-storm",
        "Trace duplicate jobs after queue retries",
        "workers/retry.py",
    ),
    (
        "timezone-boundary",
        "Fix a midnight timezone boundary regression",
        "billing/dates.py",
    ),
    (
        "webhook-signature",
        "Debug webhook signature validation mismatch",
        "api/webhooks.py",
    ),
    (
        "pagination-gap",
        "Find skipped rows in cursor pagination",
        "api/pagination.py",
    ),
)


def task_info(task_id: str) -> tuple[str, str, str] | None:
    return next((task for task in TASKS if task[0] == task_id), None)


def sequence(task: tuple[str, str, str]) -> list[ContextItem]:
    task_id, description, path = task
    items = [
        ContextItem(
            id="goal",
            role="user",
            content=f"Investigate: {description}. Preserve the error and file path.",
            step=0,
        ),
        ContextItem(
            id="policy",
            role="system",
            content="Never claim a fix without verification; keep the original constraints.",
            step=0,
        ),
    ]
    repeated_observation = (
        "Probe snapshot: inspection returned the same stable status, "
        "the same unchanged timing, and the same unchanged diagnostic summary. "
    ) * 4
    for step in range(10):
        kind = "error" if step in (1, 6) else "observation"
        content = (
            f"Error at {path}: {task_id} reproduced at investigation step {step}."
            if kind == "error"
            else (
                f"Alternate probe for {task_id}: a separate inspection showed "
                "a stable response under the isolated scenario."
                if step == 5
                else repeated_observation
            )
        )
        items.append(
            ContextItem(
                id=f"step-{step}",
                role="tool",
                kind=kind,
                content=content,
                step=step + 1,
            )
        )
    return items


def cost(
    input_tokens: int, output_tokens: int, config: Settings, role: str = "main"
) -> float | None:
    if role not in ("main", "analyzer"):
        raise ValueError("Invalid pricing role")
    input_price = (
        config.main_input_price_per_million
        if role == "main"
        else config.analyzer_input_price_per_million
    )
    output_price = (
        config.main_output_price_per_million
        if role == "main"
        else config.analyzer_output_price_per_million
    )
    if input_price is None or output_price is None:
        return None
    return round(
        (input_tokens * input_price + output_tokens * output_price) / 1_000_000,
        8,
    )


def _analyzer_for(
    main: LLMProvider, analyzer: LLMProvider | None
) -> LLMProvider:
    if isinstance(main, GeminiProvider):
        if (
            main.role != "main"
            or not isinstance(analyzer, GeminiProvider)
            or analyzer.role != "analyzer"
        ):
            raise ValueError(
                "Separate main and analyzer Gemini providers required"
            )
        return analyzer
    if isinstance(analyzer, GeminiProvider):
        if analyzer.role != "analyzer":
            raise ValueError("Gemini analyzer provider must use the analyzer role")
        return analyzer
    if isinstance(main, OllamaProvider):
        raise ValueError("Ollama main provider requires a separate Gemini analyzer")
    return analyzer if analyzer is not None else main


@dataclass
class RunResult:
    metrics: dict
    events: list[dict]


def run_agent(
    task: tuple[str, str, str], variant: str, config: Settings
) -> RunResult:
    start = time.perf_counter_ns()
    items = sequence(task)
    context: list[ContextItem] = items[:2]
    prompt_tokens = 0
    reaccessed = 0
    reacquisition_tokens = 0
    events: list[dict] = []
    required_references = {4: 1, 7: 3, 9: 6}
    for step, observation in enumerate(items[2:]):
        context.append(observation)
        if variant == "memora":
            originals = {
                item.id: item.model_copy(deep=True) for item in context
            }
            result = optimize(context, config)
            context = result.items
            events.extend(
                {"step": step, **decision_event(d, originals[d.id])}
                for d in result.decisions
                if d.action != "KEEP"
            )
        if step in required_references:
            reference = items[2 + required_references[step]]
            if reference.id not in {item.id for item in context}:
                context.append(reference)
                reaccessed += 1
                reacquisition_tokens += tokens(redact(reference.content))
                events.append(
                    {
                        "step": step,
                        "type": "reacquisition",
                        "item_id": reference.id,
                        "tokens": tokens(redact(reference.content)),
                    }
                )
        current_tokens = sum(tokens(redact(item.content)) for item in context)
        prompt_tokens += current_tokens
        events.append(
            {
                "step": step,
                "type": "execution",
                "context_items": len(context),
                "prompt_tokens": current_tokens,
            }
        )
    elapsed = (time.perf_counter_ns() - start) / 1_000_000
    metrics = {
        "task_id": task[0],
        "variant": variant,
        "main_model": config.main_model,
        "analyzer_model": None,
        "model_role": "main" if variant == "baseline" else "local",
        "steps": 10,
        "prompt_tokens": prompt_tokens,
        "output_tokens": 0,
        "reacquisitions": reaccessed,
        "reacquisition_tokens": reacquisition_tokens,
        "execution_ms": round(elapsed, 4),
        "estimated_cost_usd": cost(prompt_tokens, 0, config),
        "pricing_status": "configured"
        if cost(prompt_tokens, 0, config) is not None
        else "not_configured",
        "execution_type": "deterministic_agent",
        "llm_status": "not_attempted",
    }
    return RunResult(metrics, events)


def run_pair(
    task: tuple[str, str, str],
    config: Settings,
    store: SessionStore | None = None,
    sid: str | None = None,
    provider: LLMProvider | None = None,
    api_key: str | None = None,
) -> dict:
    if isinstance(provider, GeminiProvider) and provider.role != "main":
        raise ValueError("Task probe requires main provider")
    baseline = run_agent(task, "baseline", config)
    memora = run_agent(task, "memora", config)
    provider_status = "not_attempted"
    provider_usage = None
    provider_diagnostic = None
    if provider is not None:
        try:
            start = time.perf_counter_ns()
            reply = provider.complete(
                f"Briefly state a debugging hypothesis for: {task[1]}",
                api_key=api_key,
            )
            provider_usage = {
                "input_tokens": reply.input_tokens,
                "output_tokens": reply.output_tokens,
                "latency_ms": round(
                    (time.perf_counter_ns() - start) / 1_000_000, 4
                ),
                "estimated_cost_usd": cost(
                    reply.input_tokens, reply.output_tokens, config
                ),
            }
            provider_status = "success"
        except ProviderFailure as e:
            logging.exception("Unexpected error")
            provider_status = f"failed:{safe_failure_category(e.category)}"
            provider_diagnostic = (
                e.diagnostic.to_dict() if e.diagnostic else None
            )
    if provider_usage is not None:
        provider_usage.update(
            {"main_model": config.main_model, "model_role": "main"}
        )
    baseline.metrics["llm_status"] = provider_status
    memora.metrics["llm_status"] = provider_status
    if provider_diagnostic is not None:
        baseline.metrics["main_diagnostic"] = provider_diagnostic
        memora.metrics["main_diagnostic"] = provider_diagnostic
    if store is not None and sid is not None:
        for run in (baseline, memora):
            for event in run.events:
                store.add_event(
                    sid, {"variant": run.metrics["variant"], **event}
                )
            store.add_metric(sid, run.metrics)
    return {
        "task_id": task[0],
        "main_model": config.main_model,
        "analyzer_model": config.analyzer_model,
        "model_role": "main",
        "baseline": baseline.metrics,
        "memora": memora.metrics,
        "provider_status": provider_status,
        "provider_usage": provider_usage,
        "main_diagnostic": provider_diagnostic,
        "main_model": config.main_model,
        "analyzer_model": config.analyzer_model,
        "model_role": "main",
        "events_count": len(baseline.events) + len(memora.events),
    }


def benchmark(
    repeats: int,
    config: Settings,
    provider: LLMProvider | None = None,
    api_key: str | None = None,
) -> dict:
    results = []
    for task in TASKS:
        runs = [
            run_pair(
                task,
                config,
                provider=provider if index == 0 else None,
                api_key=api_key,
            )
            for index in range(repeats)
        ]
        results.append(
            {
                "task_id": task[0],
                "main_model": config.main_model,
                "analyzer_model": None,
                "model_role": "main",
                "repeats": repeats,
                "runs": runs,
                "mean_baseline_tokens": statistics.mean(
                    r["baseline"]["prompt_tokens"] for r in runs
                ),
                "mean_memora_tokens": statistics.mean(
                    r["memora"]["prompt_tokens"] for r in runs
                ),
                "mean_baseline_ms": statistics.mean(
                    r["baseline"]["execution_ms"] for r in runs
                ),
                "mean_memora_ms": statistics.mean(
                    r["memora"]["execution_ms"] for r in runs
                ),
            }
        )
    return {
        "tasks": results,
        "task_count": len(results),
        "repeats": repeats,
        "main_model": config.main_model,
        "analyzer_model": None,
        "model_role": "main",
        "execution_type": "deterministic_agent",
        "provider_probe_note": "When requested, one real provider call per task; failures are reported in the first run.",
    }


def _run_llm_arm(
    task: tuple[str, str, str],
    variant: str,
    config: Settings,
    provider: LLMProvider,
    api_key: str | None,
    max_steps: int,
    use_analyzer: bool,
    analyzer_provider: LLMProvider | None = None,
) -> RunResult:
    started = time.perf_counter_ns()
    fixture = sequence(task)
    context = list(fixture[:2])
    archive = {item.id: item.model_copy(deep=True) for item in fixture}
    budget = AnalyzerBudget()
    events: list[dict] = []
    main_input = main_output = analyzer_input = analyzer_output = 0
    main_total = analyzer_total = 0
    main_usage_complete = analyzer_usage_complete = True
    main_attempts = 0
    main_ms = analyzer_ms = 0.0
    reacquisitions = reacquisition_tokens = 0
    actions = {"KEEP": 0, "COMPRESS": 0, "DROP": 0}
    context_before = context_after = 0
    status = "success"
    completed = 0
    final_reply: str | None = None
    main_diagnostic = None
    analyzer_diagnostic = None
    references = {4: 1, 7: 3, 9: 6}
    for step in range(max_steps):
        context.append(fixture[step + 2].model_copy(deep=True))
        if variant == "memora":
            originals = {
                item.id: item.model_copy(deep=True) for item in context
            }
            optimized = optimize(
                context,
                config,
                budget=budget,
                provider=analyzer_provider if use_analyzer else None,
                api_key=api_key,
            )
            context = optimized.items
            context_before += optimized.before_tokens
            context_after += optimized.after_tokens
            analyzer_input += optimized.analyzer_input_tokens
            analyzer_output += optimized.analyzer_output_tokens
            analyzer_total += optimized.analyzer_total_tokens
            if (
                optimized.analyzer_calls
                and optimized.analyzer_usage_status != "complete"
            ):
                analyzer_usage_complete = False
            analyzer_ms += optimized.analyzer_latency_ms
            if optimized.analyzer_diagnostic is not None:
                analyzer_diagnostic = optimized.analyzer_diagnostic
            events.append(
                {
                    "step": step,
                    "type": "optimization",
                    "variant": variant,
                    "status": optimized.status,
                    "roi_status": optimized.roi_status,
                    "roi_eligible": optimized.roi_eligible,
                    "analyzer_calls": optimized.analyzer_calls,
                    "analyzer_model": config.analyzer_model
                    if optimized.analyzer_calls
                    else None,
                    "model_role": "analyzer"
                    if optimized.analyzer_calls
                    else None,
                    "analyzer_usage_status": optimized.analyzer_usage_status,
                    "analyzer_input_tokens": optimized.analyzer_input_tokens,
                    "analyzer_output_tokens": optimized.analyzer_output_tokens,
                    "analyzer_total_tokens": optimized.analyzer_total_tokens,
                    "analyzer_latency_ms": optimized.analyzer_latency_ms,
                    "analyzer_diagnostic": optimized.analyzer_diagnostic,
                }
            )
            for decision in optimized.decisions:
                actions[decision.action] += 1
                events.append(
                    {
                        "step": step,
                        "variant": variant,
                        **decision_event(
                            decision, originals[decision.id], api_key
                        ),
                    }
                )
        if step in references:
            reference = archive[fixture[2 + references[step]].id]
            if reference.id not in {item.id for item in context}:
                context.append(reference.model_copy(deep=True))
                reacquisitions += 1
                reacquired_tokens = tokens(redact(reference.content))
                reacquisition_tokens += reacquired_tokens
                events.append(
                    {
                        "step": step,
                        "type": "reacquisition",
                        "variant": variant,
                        "item_id": reference.id,
                        "tokens": reacquired_tokens,
                    }
                )
        prompt_context = "\n".join(
            f"{item.role} [{item.id}]: {_redact_text(redact(item.content))}"
            for item in context
        )
        prompt = (
            "You are a debugging assistant. Diagnose the task using only the "
            f"provided evidence; do not claim a verified fix without verification.\n{prompt_context}"
        )
        call_started = time.perf_counter_ns()
        main_attempts += 1
        try:
            reply = provider.complete(prompt, api_key=api_key)
        except ProviderFailure as e:
            logging.exception("Unexpected error")
            main_diagnostic = e.diagnostic.to_dict() if e.diagnostic else None
            main_ms += (time.perf_counter_ns() - call_started) / 1_000_000
            partial = getattr(e, "usage", None)
            if partial is None or not partial.usage_complete:
                main_usage_complete = False
            if partial is not None:
                main_input += partial.input_tokens
                main_output += partial.output_tokens
                main_total += (
                    partial.total_tokens
                    if partial.total_tokens is not None
                    else (
                        partial.input_tokens + partial.output_tokens
                        if partial.usage_complete
                        else 0
                    )
                )
            status = f"failed:{safe_failure_category(e.category)}"
            events.append(
                {
                    "step": step,
                    "type": "execution",
                    "variant": variant,
                    "main_model": config.main_model,
                    "model_role": "main",
                    "llm_status": status,
                    "main_diagnostic": main_diagnostic,
                }
            )
            break
        main_ms += (time.perf_counter_ns() - call_started) / 1_000_000
        if not reply.usage_complete:
            main_usage_complete = False
        main_input += reply.input_tokens
        main_output += reply.output_tokens
        main_total += (
            reply.total_tokens
            if reply.total_tokens is not None
            else (
                reply.input_tokens + reply.output_tokens
                if reply.usage_complete
                else 0
            )
        )
        completed += 1
        final_reply = reply.text
        events.append(
            {
                "step": step,
                "type": "execution",
                "variant": variant,
                "main_model": config.main_model,
                "model_role": "main",
                "llm_status": "success",
                "input_tokens": reply.input_tokens,
                "output_tokens": reply.output_tokens,
                "total_tokens": reply.total_tokens
                if reply.total_tokens is not None
                else (
                    reply.input_tokens + reply.output_tokens
                    if reply.usage_complete
                    else None
                ),
            }
        )
        assistant = ContextItem(
            id=f"assistant-{step}",
            role="assistant",
            step=step + 1,
            content=reply.text,
        )
        archive[assistant.id] = assistant.model_copy(deep=True)
        context.append(assistant)
    correctness = (
        evaluate_answer(task[0], final_reply)
        if status == "success"
        and completed == max_steps
        and final_reply is not None
        else unavailable("incomplete_run")
    )
    total_input = main_input + analyzer_input
    total_output = main_output + analyzer_output
    main_cost = (
        cost(main_input, main_output, config)
        if main_attempts and main_usage_complete
        else None
    )
    analyzer_cost = (
        cost(analyzer_input, analyzer_output, config, "analyzer")
        if budget.calls and analyzer_usage_complete
        else None
    )
    total_cost = (
        round(main_cost + (analyzer_cost or 0), 8)
        if main_cost is not None
        and (not budget.calls or analyzer_cost is not None)
        else None
    )
    usage_status = (
        "complete"
        if main_usage_complete and analyzer_usage_complete
        else "incomplete"
    )
    metrics = {
        "task_id": task[0],
        "variant": variant,
        "main_model": config.main_model,
        "analyzer_model": config.analyzer_model
        if variant == "memora" and budget.calls
        else None,
        "model_role": "main",
        "analyzer_model_role": "analyzer" if budget.calls else None,
        "usage_status": usage_status,
        "main_usage_status": "complete"
        if main_usage_complete
        else "incomplete",
        "analyzer_usage_status": "complete"
        if analyzer_usage_complete
        else "incomplete",
        "execution_type": "llm_agent",
        "steps": completed,
        "max_steps": max_steps,
        "llm_status": status,
        "main_diagnostic": main_diagnostic,
        "analyzer_diagnostic": analyzer_diagnostic,
        **correctness,
        "prompt_tokens": main_input,
        "input_tokens": total_input,
        "output_tokens": total_output,
        "total_tokens": main_total + analyzer_total
        if usage_status == "complete"
        else None,
        "main_input_tokens": main_input,
        "main_output_tokens": main_output,
        "main_total_tokens": main_total,
        "analyzer_input_tokens": analyzer_input,
        "analyzer_output_tokens": analyzer_output,
        "analyzer_total_tokens": analyzer_total,
        "analyzer_calls": budget.calls,
        "main_latency_ms": round(main_ms, 4),
        "analyzer_latency_ms": round(analyzer_ms, 4),
        "execution_ms": round(
            (time.perf_counter_ns() - started) / 1_000_000, 4
        ),
        "main_cost_usd": main_cost,
        "analyzer_cost_usd": analyzer_cost,
        "total_cost_usd": total_cost,
        "estimated_cost_usd": total_cost,
        "pricing_status": "configured"
        if total_cost is not None
        else "incomplete_or_not_configured",
        "compression_ratio": (
            round(context_after / context_before, 6)
            if context_before > 0
            else None
        ),
        "reacquisitions": reacquisitions,
        "reacquisition_tokens": reacquisition_tokens,
        "keep_count": actions["KEEP"],
        "compress_count": actions["COMPRESS"],
        "drop_count": actions["DROP"],
    }
    return RunResult(metrics, events)


def _whole_tokens(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def context_items_prompt(items: list[ContextItem]) -> str:
    return "\n".join(f"{item.role}: {item.content}" for item in items)


def main_usage_fields(
    main_usage: ProviderResult | None,
) -> tuple[int | None, int | None, int | None, bool]:
    if main_usage is None:
        return None, None, None, False
    main_input = main_usage.input_tokens
    main_output = main_usage.output_tokens
    main_total = (
        main_usage.total_tokens
        if main_usage.total_tokens is not None
        else (
            main_input + main_output if main_usage.usage_complete else None
        )
    )
    return (
        main_input,
        main_output,
        main_total,
        main_usage.usage_complete,
    )


def invoke_main_llm(
    provider: LLMProvider,
    prompt: str,
    api_key: str | None = None,
) -> tuple[
    str | None,
    str,
    ProviderResult | None,
    dict[str, str | int | float | None] | None,
    float,
]:
    started = time.perf_counter_ns()
    answer = None
    main_usage = None
    main_diagnostic = None
    status = "success"
    try:
        reply = provider.complete(prompt, api_key)
        answer = reply.text
        main_usage = reply
    except ProviderFailure as e:
        logging.exception("Unexpected error")
        status = f"failed:{safe_failure_category(e.category)}"
        main_usage = e.usage
        main_diagnostic = e.diagnostic.to_dict() if e.diagnostic else None
    latency = round((time.perf_counter_ns() - started) / 1_000_000, 4)
    return answer, status, main_usage, main_diagnostic, latency


def comparison_arm_status(provider_status: str) -> str:
    return "completed" if provider_status == "success" else "failed"


def provider_token_savings(
    baseline_total: int | None, memora_total: int | None
) -> tuple[int | None, float | None]:
    """Actual provider-token savings. Incomplete totals stay null."""
    baseline = _whole_tokens(baseline_total)
    memora = _whole_tokens(memora_total)
    if baseline is None or memora is None:
        return None, None
    saved = baseline - memora
    percent = round(saved / baseline * 100, 6) if baseline > 0 else None
    return saved, percent


def provider_arm_usage(
    input_tokens: int | None,
    output_tokens: int | None,
    total_tokens: int | None,
) -> dict[str, int | None]:
    """Provider-reported main LLM usage for one comparison arm."""
    return {
        "input_tokens": _whole_tokens(input_tokens),
        "output_tokens": _whole_tokens(output_tokens),
        "total_tokens": _whole_tokens(total_tokens),
    }


def provider_input_savings(
    baseline_input: int | None, memora_input: int | None
) -> tuple[int | None, float | None]:
    baseline = _whole_tokens(baseline_input)
    memora = _whole_tokens(memora_input)
    if baseline is None or memora is None:
        return None, None
    saved = baseline - memora
    if saved == 0:
        return 0, 0.0
    percent = round(saved / baseline * 100, 6) if baseline > 0 else None
    return saved, percent


def build_provider_comparison(
    comparison_enabled: bool,
    baseline_input: int | None,
    baseline_output: int | None,
    baseline_total: int | None,
    memora_input: int | None,
    memora_output: int | None,
    memora_total: int | None,
) -> dict | None:
    if not comparison_enabled:
        return None
    baseline = provider_arm_usage(baseline_input, baseline_output, baseline_total)
    memora = provider_arm_usage(memora_input, memora_output, memora_total)
    input_saved, input_pct = provider_input_savings(
        baseline_input, memora_input
    )
    total_saved, total_pct = provider_token_savings(baseline_total, memora_total)
    return {
        "enabled": True,
        "baseline": baseline,
        "memora": memora,
        "input_tokens_saved": input_saved,
        "total_tokens_saved": total_saved,
        "input_savings_percent": input_pct,
        "total_savings_percent": total_pct,
        "provider_usage_available": (
            baseline["total_tokens"] is not None
            and memora["total_tokens"] is not None
        ),
    }


def build_analyzer_usage(
    analyzer_calls: int,
    analyzer_input: int | None,
    analyzer_output: int | None,
    analyzer_total: int | None,
    analyzer_usage_status: str,
) -> dict:
    if analyzer_calls <= 0:
        return {
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "status": "not_attempted",
            "calls": 0,
        }
    return {
        "input_tokens": _whole_tokens(analyzer_input),
        "output_tokens": _whole_tokens(analyzer_output),
        "total_tokens": _whole_tokens(analyzer_total),
        "status": analyzer_usage_status,
        "calls": analyzer_calls,
    }


def next_cumulative_saved(previous: int, saved: int | None) -> int:
    prior = previous if _whole_tokens(previous) is not None else 0
    if saved is None:
        return prior
    return prior + saved


def cumulative_saved_tokens(metrics: list[dict]) -> int:
    rows = [row for row in metrics if row.get("type") == "prompt_savings"]
    if not rows:
        return 0
    latest = _whole_tokens(rows[-1].get("cumulative_saved_tokens"))
    if latest is not None:
        return latest
    return sum(
        saved
        for row in rows
        if (saved := _whole_tokens(row.get("saved_tokens"))) is not None
    )


def _context_estimate(
    before: int | None, after: int | None
) -> tuple[int | None, int | None, int | None, float | None]:
    if _whole_tokens(before) is None or _whole_tokens(after) is None:
        return before if _whole_tokens(before) is not None else None, (
            after if _whole_tokens(after) is not None else None
        ), None, None
    reduction = before - after
    ratio = round(after / before, 6) if before > 0 else None
    return before, after, reduction, ratio


def _input_context_savings(
    estimated_before: int | None, estimated_after: int | None
) -> tuple[int | None, float | None]:
    """Local tiktoken context before/after optimization (canonical input telemetry)."""
    before = _whole_tokens(estimated_before)
    after = _whole_tokens(estimated_after)
    if before is None or after is None:
        return None, None
    saved = before - after
    if saved == 0:
        return 0, 0.0
    percent = round(saved / before * 100, 6) if before > 0 else 0.0
    return saved, percent


def cumulative_input_tokens_saved(metrics: list[dict]) -> int:
    rows = [row for row in metrics if row.get("type") == "prompt_savings"]
    if not rows:
        return 0
    latest = _whole_tokens(rows[-1].get("cumulative_input_tokens_saved"))
    if latest is not None:
        return latest
    return sum(
        saved
        for row in rows
        if (saved := _whole_tokens(row.get("input_tokens_saved"))) is not None
    )


def prompt_savings_record(
    step: int,
    provider: str,
    model: str,
    baseline_input: int | None,
    baseline_output: int | None,
    baseline_total: int | None,
    memora_input: int | None,
    memora_output: int | None,
    memora_total: int | None,
    estimated_before: int | None,
    estimated_after: int | None,
    keep_count: int,
    compress_count: int,
    drop_count: int,
    analyzer_calls: int,
    cumulative_before: int,
    cumulative_input_before: int = 0,
    comparison_enabled: bool = True,
    analyzer_input: int | None = None,
    analyzer_output: int | None = None,
    analyzer_total: int | None = None,
    analyzer_usage_status: str = "not_attempted",
) -> dict:
    provider_saved, provider_percent = provider_token_savings(
        baseline_total, memora_total
    )
    before, after, reduction, ratio = _context_estimate(
        estimated_before, estimated_after
    )
    input_saved, input_reduction_pct = _input_context_savings(before, after)
    return {
        "type": "prompt_savings",
        "step": step,
        "provider": provider,
        "model": model,
        "baseline_input_tokens": _whole_tokens(baseline_input),
        "baseline_output_tokens": _whole_tokens(baseline_output),
        "baseline_total_tokens": _whole_tokens(baseline_total),
        "memora_input_tokens": _whole_tokens(memora_input),
        "memora_output_tokens": _whole_tokens(memora_output),
        "memora_total_tokens": _whole_tokens(memora_total),
        "input_tokens_original": before,
        "input_tokens_pruned": after,
        "input_tokens_saved": input_saved,
        "input_reduction_pct": input_reduction_pct,
        "cumulative_input_tokens_saved": next_cumulative_saved(
            cumulative_input_before, input_saved
        ),
        "output_tokens_baseline": _whole_tokens(baseline_output),
        "output_tokens_memora": _whole_tokens(memora_output),
        "saved_tokens": provider_saved,
        "savings_percent": provider_percent,
        "provider_total_saved_tokens": provider_saved,
        "provider_total_savings_percent": provider_percent,
        "cumulative_saved_tokens": next_cumulative_saved(
            cumulative_before, provider_saved
        ),
        "estimated_before_tokens": before,
        "estimated_after_tokens": after,
        "estimated_context_reduction": reduction,
        "estimated_compression_ratio": ratio,
        "keep_count": keep_count,
        "compress_count": compress_count,
        "drop_count": drop_count,
        "analyzer_calls": analyzer_calls,
        "provider_comparison": build_provider_comparison(
            comparison_enabled,
            baseline_input,
            baseline_output,
            baseline_total,
            memora_input,
            memora_output,
            memora_total,
        ),
        "analyzer": build_analyzer_usage(
            analyzer_calls,
            analyzer_input,
            analyzer_output,
            analyzer_total,
            analyzer_usage_status,
        ),
    }


def _execution(events: list[dict], step: int) -> dict | None:
    return next(
        (
            event
            for event in events
            if event.get("type") == "execution" and event.get("step") == step
        ),
        None,
    )


def _successful_usage(
    event: dict | None,
) -> tuple[int | None, int | None, int | None]:
    if event is None or event.get("llm_status") != "success":
        return None, None, None
    total = _whole_tokens(event.get("total_tokens"))
    if total is None:
        return (
            _whole_tokens(event.get("input_tokens")),
            _whole_tokens(event.get("output_tokens")),
            None,
        )
    return (
        _whole_tokens(event.get("input_tokens")),
        _whole_tokens(event.get("output_tokens")),
        total,
    )


def build_prompt_savings(
    baseline_events: list[dict],
    memora_events: list[dict],
    provider: str,
    model: str,
    cumulative_before: int = 0,
    cumulative_input_before: int = 0,
) -> list[dict]:
    steps = sorted(
        {
            event.get("step")
            for event in [*baseline_events, *memora_events]
            if event.get("type") == "execution"
            and _whole_tokens(event.get("step")) is not None
        }
    )
    records = []
    cumulative = cumulative_before
    cumulative_input = cumulative_input_before
    for step in steps:
        baseline_input, baseline_output, baseline_total = _successful_usage(
            _execution(baseline_events, step)
        )
        memora_input, memora_output, memora_total = _successful_usage(
            _execution(memora_events, step)
        )
        optimization = next(
            (
                event
                for event in memora_events
                if event.get("type") == "optimization"
                and event.get("step") == step
            ),
            None,
        )
        analyzer_calls = (
            _whole_tokens(optimization.get("analyzer_calls")) or 0
            if optimization is not None
            else 0
        )
        if analyzer_calls and (
            optimization is None
            or optimization.get("analyzer_usage_status") != "complete"
            or _whole_tokens(optimization.get("analyzer_total_tokens")) is None
            or memora_total is None
        ):
            memora_total = None
        elif analyzer_calls and memora_total is not None:
            memora_input = (memora_input or 0) + (
                _whole_tokens(optimization.get("analyzer_input_tokens")) or 0
            )
            memora_output = (memora_output or 0) + (
                _whole_tokens(optimization.get("analyzer_output_tokens")) or 0
            )
            memora_total += _whole_tokens(
                optimization.get("analyzer_total_tokens")
            )
        decisions = [
            event
            for event in memora_events
            if event.get("type") == "decision" and event.get("step") == step
        ]
        before = after = None
        if decisions:
            before = sum(_whole_tokens(event.get("before_tokens")) or 0 for event in decisions)
            after = sum(_whole_tokens(event.get("after_tokens")) or 0 for event in decisions)
        record = prompt_savings_record(
            step,
            provider,
            model,
            baseline_input,
            baseline_output,
            baseline_total,
            memora_input,
            memora_output,
            memora_total,
            before,
            after,
            sum(event.get("action") == "KEEP" for event in decisions),
            sum(event.get("action") == "COMPRESS" for event in decisions),
            sum(event.get("action") == "DROP" for event in decisions),
            analyzer_calls,
            cumulative,
            cumulative_input,
        )
        cumulative = record["cumulative_saved_tokens"]
        cumulative_input = record["cumulative_input_tokens_saved"]
        records.append(record)
    return records


def run_llm_pair(
    task: tuple[str, str, str],
    config: Settings,
    provider: LLMProvider,
    store: SessionStore | None = None,
    sid: str | None = None,
    api_key: str | None = None,
    max_steps: int = 3,
    use_analyzer: bool = True,
    analyzer_provider: LLMProvider | None = None,
) -> dict:
    if not 1 <= max_steps <= 10:
        raise ValueError("max_steps must be between 1 and 10")
    analyzer = _analyzer_for(provider, analyzer_provider)
    baseline = _run_llm_arm(
        task, "baseline", config, provider, api_key, max_steps, False
    )
    memora = _run_llm_arm(
        task,
        "memora",
        config,
        provider,
        api_key,
        max_steps,
        use_analyzer,
        analyzer,
    )
    if store is not None and sid is not None:
        for run in (baseline, memora):
            for event in run.events:
                store.add_event(sid, event)
            store.add_metric(sid, run.metrics)
    carried = (
        cumulative_saved_tokens(store.get_metrics(sid))
        if store is not None and sid is not None
        else 0
    )
    prompt_savings = build_prompt_savings(
        baseline.events,
        memora.events,
        config.main_provider,
        config.main_model,
        carried,
    )
    if store is not None and sid is not None:
        for record in prompt_savings:
            store.add_metric(sid, record)
    base = baseline.metrics
    optimized = memora.metrics
    comparable = (
        base["llm_status"] == optimized["llm_status"] == "success"
        and base["usage_status"] == optimized["usage_status"] == "complete"
    )
    return {
        "task_id": task[0],
        "execution_mode": "llm",
        "main_model": config.main_model,
        "analyzer_model": config.analyzer_model
        if optimized["analyzer_calls"]
        else None,
        "model_role": "main",
        "baseline": base,
        "memora": optimized,
        "provider_status": "success" if comparable else "failed",
        "provider_usage": None,
        "net_tokens_saved": (
            base["total_tokens"] - optimized["total_tokens"]
            if comparable
            else None
        ),
        "net_input_tokens_saved": (
            base["input_tokens"] - optimized["input_tokens"]
            if comparable
            else None
        ),
        "net_output_tokens_saved": (
            base["output_tokens"] - optimized["output_tokens"]
            if comparable
            else None
        ),
        "net_cost_saved_usd": round(
            base["total_cost_usd"] - optimized["total_cost_usd"], 8
        )
        if comparable
        and base["total_cost_usd"] is not None
        and optimized["total_cost_usd"] is not None
        else None,
        "events_count": len(baseline.events) + len(memora.events),
        "events": [*baseline.events, *memora.events],
        "prompt_savings": prompt_savings,
        "cumulative_saved_tokens": (
            prompt_savings[-1]["cumulative_saved_tokens"]
            if prompt_savings
            else carried
        ),
    }


def run_llm_benchmark(
    repeats: int,
    config: Settings,
    provider: LLMProvider,
    api_key: str | None = None,
    max_steps: int = 3,
    use_analyzer: bool = True,
    analyzer_provider: LLMProvider | None = None,
) -> dict:
    if not 3 <= repeats <= 10:
        raise ValueError("repeats must be between 3 and 10")
    results = []
    for task in TASKS:
        runs = [
            run_llm_pair(
                task,
                config,
                provider,
                api_key=api_key,
                max_steps=max_steps,
                use_analyzer=use_analyzer,
                analyzer_provider=analyzer_provider,
            )
            for _ in range(repeats)
        ]
        completed = [r for r in runs if r["provider_status"] == "success"]
        results.append(
            {
                "task_id": task[0],
                "main_model": config.main_model,
                "analyzer_model": config.analyzer_model
                if use_analyzer
                else None,
                "model_role": "main",
                "repeats": repeats,
                "successful_pairs": len(completed),
                "failed_attempts": len(runs) - len(completed),
                "runs": [
                    {k: v for k, v in run.items() if k != "events"}
                    for run in runs
                ],
                "mean_baseline_tokens": statistics.mean(
                    r["baseline"]["total_tokens"] for r in completed
                )
                if completed
                else None,
                "mean_memora_tokens": statistics.mean(
                    r["memora"]["total_tokens"] for r in completed
                )
                if completed
                else None,
                "mean_baseline_ms": statistics.mean(
                    r["baseline"]["execution_ms"] for r in completed
                )
                if completed
                else None,
                "mean_memora_ms": statistics.mean(
                    r["memora"]["execution_ms"] for r in completed
                )
                if completed
                else None,
                "mean_net_tokens_saved": statistics.mean(
                    r["net_tokens_saved"] for r in completed
                )
                if completed
                else None,
                "mean_net_cost_saved_usd": statistics.mean(
                    r["net_cost_saved_usd"] for r in completed
                )
                if completed
                and all(r["net_cost_saved_usd"] is not None for r in completed)
                else None,
                "mean_baseline_main_tokens": statistics.mean(
                    r["baseline"]["main_total_tokens"] for r in completed
                )
                if completed
                else None,
                "mean_memora_main_tokens": statistics.mean(
                    r["memora"]["main_total_tokens"] for r in completed
                )
                if completed
                else None,
                "mean_memora_analyzer_tokens": statistics.mean(
                    r["memora"]["analyzer_total_tokens"] for r in completed
                )
                if completed
                else None,
                "mean_baseline_input_tokens": statistics.mean(
                    r["baseline"]["input_tokens"] for r in completed
                )
                if completed
                else None,
                "mean_baseline_output_tokens": statistics.mean(
                    r["baseline"]["output_tokens"] for r in completed
                )
                if completed
                else None,
                "mean_memora_input_tokens": statistics.mean(
                    r["memora"]["input_tokens"] for r in completed
                )
                if completed
                else None,
                "mean_memora_output_tokens": statistics.mean(
                    r["memora"]["output_tokens"] for r in completed
                )
                if completed
                else None,
                "mean_memora_analyzer_input_tokens": statistics.mean(
                    r["memora"]["analyzer_input_tokens"] for r in completed
                )
                if completed
                else None,
                "mean_memora_analyzer_output_tokens": statistics.mean(
                    r["memora"]["analyzer_output_tokens"] for r in completed
                )
                if completed
                else None,
                "mean_baseline_main_ms": statistics.mean(
                    r["baseline"]["main_latency_ms"] for r in completed
                )
                if completed
                else None,
                "mean_memora_main_ms": statistics.mean(
                    r["memora"]["main_latency_ms"] for r in completed
                )
                if completed
                else None,
                "mean_memora_analyzer_ms": statistics.mean(
                    r["memora"]["analyzer_latency_ms"] for r in completed
                )
                if completed
                else None,
                "mean_baseline_cost_usd": statistics.mean(
                    r["baseline"]["total_cost_usd"] for r in completed
                )
                if completed
                and all(
                    r["baseline"]["total_cost_usd"] is not None
                    for r in completed
                )
                else None,
                "mean_memora_cost_usd": statistics.mean(
                    r["memora"]["total_cost_usd"] for r in completed
                )
                if completed
                and all(
                    r["memora"]["total_cost_usd"] is not None for r in completed
                )
                else None,
                "mean_memora_main_cost_usd": statistics.mean(
                    r["memora"]["main_cost_usd"] for r in completed
                )
                if completed
                and all(
                    r["memora"]["main_cost_usd"] is not None for r in completed
                )
                else None,
                "mean_memora_analyzer_cost_usd": statistics.mean(
                    r["memora"]["analyzer_cost_usd"] for r in completed
                )
                if completed
                and all(
                    r["memora"]["analyzer_cost_usd"] is not None
                    for r in completed
                )
                else None,
            }
        )
    return {
        "tasks": results,
        "task_count": len(results),
        "repeats": repeats,
        "execution_mode": "llm",
        "main_model": config.main_model,
        "analyzer_model": config.analyzer_model if use_analyzer else None,
        "model_role": "main",
        "execution_type": "llm_agent",
        "provider_probe_note": "Both arms execute independently on every repeat; no probe calls.",
    }
