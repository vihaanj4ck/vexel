import asyncio
import hashlib
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Header, HTTPException, Path, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.config import (
    Settings,
    env_int,
    is_production,
    settings,
)
from backend.security import (
    UUID_PATTERN,
    BodyLimitMiddleware,
    RateLimiter,
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
    UnsafeBaseUrl,
    allowed_models,
    check_model_allowed,
    cors_origins,
    heavy_limits,
    require_enabled,
    require_within,
    validate_custom_base_url,
)
from backend.engine import (
    benchmark,
    comparison_arm_status,
    context_items_prompt,
    cost,
    cumulative_saved_tokens,
    cumulative_input_tokens_saved,
    invoke_main_llm,
    main_cache_fields,
    main_usage_fields,
    prompt_savings_record,
    run_pair,
    run_llm_pair,
    run_llm_benchmark,
    task_info,
)
from backend.models import (
    BenchmarkRequest,
    ChatRequest,
    DemoRequest,
    ProviderDetectRequest,
    PruneRequest,
    SessionCreate,
)
from backend.optimizer import AnalyzerBudget, keep_all, optimize
from backend.outbound import run_outbound
from backend.provider_catalog import (
    CURATED_MODELS,
    CUSTOM_PROVIDER,
    HTTP_PROVIDERS,
    KEYED_PROVIDERS,
    probe as probe_provider,
)
from backend.provider import (
    analyzer_llm_provider,
    chat_main_provider_http_error,
    upstream_failure_error,
    main_llm_provider,
)
from backend.progress_memory import (
    event_row as progress_memory_event,
    progress_memory_config,
    progress_store,
    run_progress_memory,
)
from backend.progress_memory_gemini import (
    gemini_progress_analyzer,
)
from backend.storage import _scrub, decision_event, store

# Experimental Progress Memory analyzer factory (PROGRESS_MEMORY_ENABLED).
# Replace to swap the analyzer provider; the memory engine is vendor neutral.
progress_analyzer_factory = gemini_progress_analyzer

PRODUCTION = is_production()
# Interactive docs and the OpenAPI schema are development conveniences only.
api = FastAPI(
    title="Vexel API",
    version="1.0.0",
    docs_url=None if PRODUCTION else "/docs",
    redoc_url=None if PRODUCTION else "/redoc",
    openapi_url=None if PRODUCTION else "/openapi.json",
)

rate_limiter = RateLimiter.from_env()
MAX_REQUEST_BYTES = env_int("VEXEL_MAX_REQUEST_BYTES", 2_097_152, 1_024, 16_777_216)
# Starlette runs the LAST added middleware first (outermost). Order, outer to
# inner: security headers -> CORS -> body limit -> rate limit -> app. CORS and
# header coverage therefore also apply to 413/429 responses.
api.add_middleware(RateLimitMiddleware, limiter=rate_limiter)
api.add_middleware(BodyLimitMiddleware, max_bytes=MAX_REQUEST_BYTES)
api.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Session-Token"],
)
api.add_middleware(
    SecurityHeadersMiddleware,
    production=PRODUCTION,
    hsts_max_age=env_int("VEXEL_HSTS_MAX_AGE", 31_536_000, 0, 63_072_000),
)

SessionId = Annotated[str, Path(pattern=UUID_PATTERN, max_length=36)]
SessionToken = Annotated[str | None, Header(max_length=128)]

# Caps concurrent demo/benchmark runs so they cannot exhaust the thread pool.
_heavy_slots = asyncio.Semaphore(heavy_limits().max_concurrent)


@asynccontextmanager
async def _heavy_slot():
    if _heavy_slots.locked():
        raise HTTPException(
            status_code=429,
            headers={"Retry-After": "30"},
            detail={
                "code": "busy",
                "message": "Another demo or benchmark run is in progress. "
                "Try again shortly.",
            },
        )
    async with _heavy_slots:
        yield


@api.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "validation_error",
                "message": "Invalid request",
                "fields": [
                    {
                        "location": ".".join(str(part) for part in err["loc"]),
                        "type": err["type"],
                    }
                    for err in exc.errors()
                ],
            }
        },
    )


@api.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    detail = (
        exc.detail
        if isinstance(exc.detail, dict)
        else {"code": "http_error", "message": "Request could not be completed"}
    )
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": detail},
        headers=exc.headers,
    )


@api.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    logging.error("internal_error")
    return JSONResponse(
        status_code=500,
        content={
            "error": {
                "code": "internal_error",
                "message": "Internal server error",
            }
        },
    )


# /v1/health must answer fast (Render probes it, and cold Supabase checks can
# take seconds). The schema probe runs in a worker thread; if it is not done
# within this budget we answer with the cached status and let it finish in the
# background so the next call sees the result.
_HEALTH_PROBE_BUDGET_S = 1.0
_health_probe: asyncio.Future | None = None


async def _persistence_status() -> str:
    global _health_probe
    if _health_probe is None or _health_probe.done():
        _health_probe = asyncio.ensure_future(asyncio.to_thread(store.check_schema))
    try:
        return await asyncio.wait_for(
            asyncio.shield(_health_probe), _HEALTH_PROBE_BUDGET_S
        )
    except asyncio.TimeoutError:
        return store.persistence_status
    except Exception:
        return store.persistence_status


@api.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
async def root():
    """Cheap liveness answer for platform probes that hit the root path."""
    return {"status": "ok", "service": "vexel-api", "health": "/v1/health"}


@api.get("/v1/health")
async def health():
    persistence = await _persistence_status()
    return {
        "status": "ok",
        "persistence": persistence,
        "main_provider": settings().main_provider,
        "main_model": settings().main_model,
        "analyzer_model": settings().analyzer_model,
        "model_role": "main",
        "analyzer_model_role": "analyzer",
        "demo_available": True,
    }


@api.post("/v1/prune")
async def prune(data: PruneRequest):
    """Deterministic Keep/Compress/Drop over the given items. No API key, no
    session, no storage; the CPU-bound work runs off the event loop."""
    config = settings()
    started = time.perf_counter_ns()
    result = await asyncio.to_thread(
        optimize, data.items, config, AnalyzerBudget(), None
    )
    latency_ms = round((time.perf_counter_ns() - started) / 1_000_000, 3)
    saved = result.before_tokens - result.after_tokens
    return {
        "mode": "deterministic",
        "latency_ms": latency_ms,
        "before_tokens": result.before_tokens,
        "after_tokens": result.after_tokens,
        "saved_tokens": saved,
        "saved_pct": round(saved / result.before_tokens * 100, 1)
        if result.before_tokens
        else 0.0,
        "counts": {
            action: sum(d.action == action for d in result.decisions)
            for action in ("KEEP", "COMPRESS", "DROP")
        },
        "prefix_items": result.prefix_items,
        "prefix_preserved": result.prefix_preserved,
        "cache_safe": result.cache_safe,
        "decisions": [d.model_dump() for d in result.decisions],
    }


@api.post("/v1/sessions", status_code=201)
async def create_session(data: SessionCreate):
    return await asyncio.to_thread(store.create, data.label)


@api.get("/v1/sessions/{session_id}")
async def get_session(session_id: SessionId, x_session_token: SessionToken = None):
    return await asyncio.to_thread(store.get, session_id, x_session_token)


@api.get("/v1/sessions/{session_id}/events")
async def get_events(session_id: SessionId, x_session_token: SessionToken = None):
    await asyncio.to_thread(store.get, session_id, x_session_token)
    return {"events": await asyncio.to_thread(store.get_events, session_id)}


@api.get("/v1/sessions/{session_id}/events/{event_id}/restore")
async def restore_event(
    session_id: SessionId,
    event_id: Annotated[str, Path(max_length=64)],
    x_session_token: SessionToken = None,
):
    await asyncio.to_thread(store.get, session_id, x_session_token)
    for event in await asyncio.to_thread(store.get_events, session_id):
        if event["id"] == event_id:
            original = event.get("original_item")
            if (
                event.get("type") in ("decision", "optimization")
                and event.get("action") in ("COMPRESS", "DROP")
                and isinstance(original, dict)
                and all(
                    isinstance(original.get(key), str)
                    for key in ("id", "role", "kind", "content")
                )
            ):
                return {
                    "action": event["action"],
                    "original_item": _scrub(original, "original_item"),
                }
            break
    raise HTTPException(
        status_code=404,
        detail={
            "code": "event_not_reversible",
            "message": "Event not found or not reversible",
        },
    )


@api.get("/v1/sessions/{session_id}/metrics")
async def get_metrics(session_id: SessionId, x_session_token: SessionToken = None):
    await asyncio.to_thread(store.get, session_id, x_session_token)
    return {"metrics": await asyncio.to_thread(store.get_metrics, session_id)}


def _default_model(base: Settings, provider: str) -> str:
    if provider == CUSTOM_PROVIDER:
        return ""  # the caller must name the model for their own endpoint
    if provider == "gemini":
        # Operator-run Gemini keeps its configured main model; BYOK callers get
        # the first curated model (Flash-Lite) so free-tier keys are not
        # trapped on an overloaded flagship.
        if base.main_provider == "gemini":
            return base.gemini_main_model
        return CURATED_MODELS["gemini"][0]
    if provider == "ollama":
        return base.ollama_model
    return CURATED_MODELS[provider][0]


@api.post("/v1/providers/detect")
async def detect_provider_endpoint(data: ProviderDetectRequest):
    """Detect the provider from a pasted key and list the models it can use.

    The key is used for one models-list request to the provider's official
    host. It is never logged, stored or returned, and a failed or slow probe
    falls back to the curated model list.
    """
    base = settings()
    allowed = {
        provider: allowed_models(provider, _default_model(base, provider))
        for provider in KEYED_PROVIDERS
    }
    result = await run_outbound(
        probe_provider,
        data.api_key,
        allowed,
        None,
        data.provider_override,
    )
    return JSONResponse(
        content=result.to_dict(), headers={"Cache-Control": "no-store"}
    )


def _chat_config(
    base: Settings,
    requested: str | None,
    main_model: str | None = None,
    custom_base_url: str | None = None,
) -> Settings:
    selected = requested or base.main_provider
    default_model = _default_model(base, selected)
    model = (main_model or "").strip() or default_model
    if selected == base.main_provider and model == base.main_model:
        return base
    return Settings(
        main_provider=selected,
        main_model=model,
        custom_base_url=custom_base_url,
        byok=True,
        analyzer_model=base.analyzer_model,
        ollama_base_url=base.ollama_base_url,
        ollama_reasoning_effort=base.ollama_reasoning_effort,
        timeout_ms=base.timeout_ms,
        gemini_max_attempts=base.gemini_max_attempts,
        roi_min_savings=base.roi_min_savings,
        roi_min_ratio=base.roi_min_ratio,
        analyzer_estimated_tokens=base.analyzer_estimated_tokens,
        max_analyzer_calls=base.max_analyzer_calls,
        main_input_price_per_million=base.main_input_price_per_million,
        main_output_price_per_million=base.main_output_price_per_million,
        analyzer_input_price_per_million=base.analyzer_input_price_per_million,
        analyzer_output_price_per_million=base.analyzer_output_price_per_million,
    )


@api.post("/v1/chat/completions")
async def chat(data: ChatRequest, x_session_token: SessionToken = None):
    await asyncio.to_thread(store.get, data.session_id, x_session_token)
    base = settings()
    # Validate provider/model/key policy BEFORE any provider is constructed.
    selected = data.provider or base.main_provider
    custom_base_url: str | None = None
    if selected == CUSTOM_PROVIDER:
        # Cheap checks first: no DNS lookup for a request that cannot succeed.
        if not data.api_key:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "api_key_required",
                    "message": "An API key is required for custom requests.",
                    "provider": selected,
                },
            )
        if not (data.main_model or "").strip():
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "model_required",
                    "message": "A model name is required for a custom provider.",
                    "provider": selected,
                },
            )
        try:
            # DNS lookup: keep it off the event loop.
            endpoint = await run_outbound(
                validate_custom_base_url, data.base_url or ""
            )
        except UnsafeBaseUrl as error:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "invalid_base_url",
                    "message": str(error),
                    "provider": selected,
                },
            ) from None
        custom_base_url = endpoint.base_url
    elif data.base_url:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "base_url_not_allowed",
                "message": "base_url is only accepted with provider 'custom'.",
                "provider": selected,
            },
        )
    default_model = _default_model(base, selected)
    check_model_allowed(
        selected, (data.main_model or "").strip() or default_model, default_model
    )
    if selected == "gemini" and is_production() and not data.api_key:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "api_key_required",
                "message": "A Gemini API key is required for Gemini requests.",
                "provider": "gemini",
            },
        )
    if selected in HTTP_PROVIDERS and not data.api_key:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "api_key_required",
                "message": f"An API key is required for {selected} requests.",
                "provider": selected,
            },
        )
    config = _chat_config(base, data.provider, data.main_model, custom_base_url)
    provider = main_llm_provider(config)
    analyzer_provider = analyzer_llm_provider(config)
    # The analyzer is a Gemini model. A caller's OpenAI/Anthropic/Groq key
    # cannot pay for it, so those requests use deterministic pruning only.
    analyzer_allowed = selected in ("ollama", "gemini")
    # Off unless asked for: a comparison runs the provider twice (2x tokens).
    # The web UI always sends the field; direct API clients opt in explicitly.
    comparison_on = bool(data.comparison_enabled)
    started = time.perf_counter_ns()
    baseline_status_label = "not_attempted"
    baseline_input = baseline_output = baseline_total = None
    baseline_answer = None
    if comparison_on:
        baseline_prompt = context_items_prompt(data.items)
        (
            baseline_answer,
            baseline_status,
            baseline_usage,
            _baseline_diagnostic,
            _baseline_latency,
        ) = await run_outbound(
            invoke_main_llm, provider, baseline_prompt, data.api_key
        )
        baseline_status_label = comparison_arm_status(baseline_status)
        # A failed baseline arm (even one that reported usage) is never scored.
        baseline_input, baseline_output, baseline_total, _ = (
            main_usage_fields(baseline_usage)
            if baseline_status == "success"
            else (None, None, None, False)
        )
    original_items = {
        item.id: item.model_copy(deep=True) for item in data.items
    }
    result = (
        await run_outbound(  # may call the analyzer model
            optimize,
            data.items,
            config,
            AnalyzerBudget(),
            analyzer_provider
            if data.optimize and data.use_analyzer and analyzer_allowed
            else None,
            # BYOK: the caller's key also pays for the analyzer. Without a
            # key (demo/Ollama) the analyzer uses the server key.
            api_key=data.api_key,
        )
        if data.optimize
        else keep_all(data.items, "optimization_disabled")
    )
    def _store_decisions() -> None:
        for decision in result.decisions:
            store.add_event(
                data.session_id,
                decision_event(
                    decision, original_items[decision.id], data.api_key
                ),
            )

    await asyncio.to_thread(_store_decisions)
    prompt_items = result.items
    progress_memory = None
    pm_config = progress_memory_config()
    if pm_config.enabled:
        # Runs beside the optimizer (never inside it) and never raises.
        prompt_items, progress_memory = await run_outbound(
            run_progress_memory,
            store=progress_store,
            session_id=data.session_id,
            items=data.items,
            prompt_items=result.items,
            current_tokens=result.after_tokens,
            cfg=pm_config,
            analyzer_factory=lambda: progress_analyzer_factory(config),
            api_key=None,
            cost_fn=lambda i, o: cost(i, o, config, "analyzer"),
        )
        pm_event = progress_memory_event(
            progress_memory, max((i.step for i in data.items), default=0)
        )
        if pm_event is not None:
            await asyncio.to_thread(store.add_event, data.session_id, pm_event)
    prompt = context_items_prompt(prompt_items)
    (
        answer,
        status,
        main_usage,
        main_diagnostic,
        main_latency,
    ) = await run_outbound(invoke_main_llm, provider, prompt, data.api_key)
    if status != "success":
        logging.warning("chat main provider %s", status)
    vexel_status_label = comparison_arm_status(status)
    analyzer_input = result.analyzer_input_tokens
    analyzer_output = result.analyzer_output_tokens
    analyzer_total = result.analyzer_total_tokens
    main_input, main_output, main_total, main_complete = main_usage_fields(
        main_usage
    )
    main_cached, main_cache_created = main_cache_fields(main_usage)
    analyzer_complete = result.analyzer_usage_status in (
        "complete",
        "not_attempted",
    )
    measured = main_usage is not None or result.analyzer_calls > 0
    complete = main_complete and analyzer_complete
    total_input = (main_input or 0) + analyzer_input if complete else None
    total_output = (main_output or 0) + analyzer_output if complete else None
    total_tokens = (main_total or 0) + analyzer_total if complete else None
    main_cost = cost(main_input, main_output, config) if main_complete else None
    analyzer_cost = result.analyzer_cost_usd
    total_cost = (
        round(main_cost + (analyzer_cost or 0), 8)
        if main_cost is not None
        and (not result.analyzer_calls or analyzer_cost is not None)
        else None
    )
    usage_status = "complete" if complete else "incomplete"
    usage = (
        {
            "main_model": config.main_model,
            "analyzer_model": config.analyzer_model
            if result.analyzer_calls
            else None,
            "model_role": "main",
            "analyzer_model_role": "analyzer"
            if result.analyzer_calls
            else None,
            "usage_status": usage_status,
            "main_diagnostic": main_diagnostic,
            "analyzer_diagnostic": result.analyzer_diagnostic,
            "main_usage_status": "complete" if main_complete else "incomplete",
            "main_finish_reason": getattr(main_usage, "finish_reason", None),
            "analyzer_usage_status": result.analyzer_usage_status,
            "input_tokens": total_input,
            "output_tokens": total_output,
            "total_tokens": total_tokens,
            "estimated_cost_usd": total_cost,
            "main_input_tokens": main_input,
            "main_output_tokens": main_output,
            "main_total_tokens": main_total,
            "main_cost_usd": main_cost,
            "main_cached_input_tokens": main_cached,
            "main_cache_creation_tokens": main_cache_created,
            "main_latency_ms": main_latency,
            "analyzer_input_tokens": analyzer_input,
            "analyzer_output_tokens": analyzer_output,
            "analyzer_total_tokens": analyzer_total,
            "analyzer_calls": result.analyzer_calls,
            "analyzer_latency_ms": result.analyzer_latency_ms,
            "analyzer_cost_usd": analyzer_cost,
            "total_cost_usd": total_cost,
        }
        if measured
        else None
    )
    elapsed = round((time.perf_counter_ns() - started) / 1_000_000, 4)
    await asyncio.to_thread(
        store.add_event,
        data.session_id,
        {
            "type": "optimization",
            "status": result.status,
            "decisions": [
                {
                    **d.model_dump(exclude={"id"}),
                    "item_id_hash": hashlib.sha256(d.id.encode()).hexdigest()[
                        :16
                    ],
                }
                for d in result.decisions
            ],
            "analyzer_calls": result.analyzer_calls,
            "analyzer_diagnostic": result.analyzer_diagnostic,
        },
    )
    metric = {
        "type": "chat",
        "main_model": config.main_model,
        "analyzer_model": config.analyzer_model
        if result.analyzer_calls
        else None,
        "model_role": "main",
        "analyzer_model_role": "analyzer" if result.analyzer_calls else None,
        "usage_status": usage_status,
        "main_usage_status": "complete" if main_complete else "incomplete",
        "analyzer_usage_status": result.analyzer_usage_status,
        "main_latency_ms": main_latency,
        "before_tokens": result.before_tokens,
        "after_tokens": result.after_tokens,
        "input_tokens": total_input,
        "output_tokens": total_output,
        "total_tokens": total_tokens,
        "main_input_tokens": main_input,
        "main_output_tokens": main_output,
        "main_total_tokens": main_total,
        "main_cost_usd": main_cost,
        "main_cached_input_tokens": main_cached,
        "main_cache_creation_tokens": main_cache_created,
        "analyzer_input_tokens": analyzer_input,
        "analyzer_output_tokens": analyzer_output,
        "analyzer_total_tokens": analyzer_total,
        "analyzer_calls": result.analyzer_calls,
        "analyzer_latency_ms": result.analyzer_latency_ms,
        "analyzer_cost_usd": analyzer_cost,
        "total_cost_usd": total_cost,
        "estimated_cost_usd": total_cost,
        "execution_ms": elapsed,
        "llm_status": status,
        "main_diagnostic": main_diagnostic,
        "analyzer_diagnostic": result.analyzer_diagnostic,
    }
    await asyncio.to_thread(store.add_metric, data.session_id, metric)
    stored_metrics = await asyncio.to_thread(store.get_metrics, data.session_id)
    prior_savings = cumulative_saved_tokens(stored_metrics)
    prior_input_savings = cumulative_input_tokens_saved(stored_metrics)
    prompt_step = sum(row.get("type") == "prompt_savings" for row in stored_metrics)
    vexel_provider_measured = (
        status == "success" and main_complete and main_total is not None
    )
    if not comparison_on:
        baseline_input = baseline_output = baseline_total = None
    prompt_savings = prompt_savings_record(
        prompt_step,
        config.main_provider,
        config.main_model,
        baseline_input if comparison_on else None,
        baseline_output if comparison_on else None,
        baseline_total if comparison_on else None,
        main_input if vexel_provider_measured else None,
        main_output if vexel_provider_measured else None,
        main_total if vexel_provider_measured else None,
        result.before_tokens,
        result.after_tokens,
        sum(decision.action == "KEEP" for decision in result.decisions),
        sum(decision.action == "COMPRESS" for decision in result.decisions),
        sum(decision.action == "DROP" for decision in result.decisions),
        result.analyzer_calls,
        prior_savings,
        prior_input_savings,
        comparison_on,
        analyzer_input if result.analyzer_calls else None,
        analyzer_output if result.analyzer_calls else None,
        analyzer_total if result.analyzer_calls else None,
        result.analyzer_usage_status,
    )
    await asyncio.to_thread(store.add_metric, data.session_id, prompt_savings)
    http_error = chat_main_provider_http_error(config, status)
    if http_error is not None:
        status_code, detail = http_error
        raise HTTPException(status_code=status_code, detail=detail)
    response = {
        "session_id": data.session_id,
        "provider": config.main_provider,
        "main_model": config.main_model,
        "analyzer_model": config.analyzer_model
        if result.analyzer_calls
        else None,
        "model_role": "main",
        "comparison_enabled": comparison_on,
        "comparison": {
            "enabled": comparison_on,
            "baseline_status": baseline_status_label,
            "vexel_status": vexel_status_label,
        },
        "answer": answer,
        "provider_status": status,
        "main_diagnostic": main_diagnostic,
        "analyzer_diagnostic": result.analyzer_diagnostic,
        "usage": usage,
        "prompt_savings": prompt_savings,
        "optimization": result.model_dump(exclude={"items"}),
        "metrics": metric,
        "persistence": store.persistence_status,
    }
    if status.startswith("failed:") and config.main_provider != "ollama":
        # Hosted-provider failure: fixed, sanitized "<status>: <hint>" only.
        response["upstream_error"] = upstream_failure_error(
            config, status.removeprefix("failed:"), main_diagnostic
        )[1]
    if progress_memory is not None:
        response["progress_memory"] = progress_memory
    return response


@api.post("/v1/demo/run")
async def demo(data: DemoRequest):
    limits = heavy_limits()
    require_enabled(limits.demo_enabled, "The demo run endpoint")
    require_within(data.max_steps, limits.demo_max_steps, "max_steps")
    async with _heavy_slot():
        return await _demo_run(data)


async def _demo_run(data: DemoRequest):
    task = task_info(data.task_id)
    if task is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "unknown_task", "message": "Unknown demo task"},
        )
    session = await asyncio.to_thread(store.create, f"Demo: {task[0]}")
    config = settings()
    if data.execution_mode == "llm":
        result = await run_outbound(
            run_llm_pair,
            task,
            config,
            main_llm_provider(config),
            store,
            session["id"],
            data.api_key,
            data.max_steps,
            data.use_analyzer,
            analyzer_llm_provider(config),
        )
    else:
        result = await run_outbound(
            run_pair,
            task,
            config,
            store,
            session["id"],
            main_llm_provider(config) if data.attempt_llm else None,
            data.api_key,
        )
    return {
        "execution_mode": data.execution_mode,
        "main_model": config.main_model,
        "analyzer_model": config.analyzer_model
        if data.execution_mode == "llm" and data.use_analyzer
        else None,
        "model_role": "main",
        "analyzer_model_role": "analyzer"
        if data.execution_mode == "llm" and data.use_analyzer
        else None,
        "session": session,
        "result": result,
        "persistence": store.persistence_status,
    }


@api.post("/v1/benchmarks/run")
async def run_benchmarks(data: BenchmarkRequest):
    limits = heavy_limits()
    require_enabled(limits.benchmarks_enabled, "The benchmark endpoint")
    require_within(data.repeats, limits.benchmark_max_repeats, "repeats")
    require_within(data.max_steps, limits.benchmark_max_steps, "max_steps")
    async with _heavy_slot():
        return await _run_benchmarks(data)


async def _run_benchmarks(data: BenchmarkRequest):
    config = settings()
    if data.execution_mode == "llm":
        result = await run_outbound(
            run_llm_benchmark,
            data.repeats,
            config,
            main_llm_provider(config),
            data.api_key,
            data.max_steps,
            data.use_analyzer,
            analyzer_llm_provider(config),
        )
    else:
        result = await run_outbound(
            benchmark,
            data.repeats,
            config,
            main_llm_provider(config) if data.attempt_llm else None,
            data.api_key,
        )
    await asyncio.to_thread(store.save_benchmark, result)
    return {
        **result,
        "execution_mode": data.execution_mode,
        "main_model": config.main_model,
        "analyzer_model": config.analyzer_model
        if data.execution_mode == "llm" and data.use_analyzer
        else None,
        "model_role": "main",
        "analyzer_model_role": "analyzer"
        if data.execution_mode == "llm" and data.use_analyzer
        else None,
        "persistence": store.persistence_status,
    }
