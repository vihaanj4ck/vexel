import logging
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from typing import Literal, Protocol
from urllib.parse import urlparse

import httpx
from google import genai
from google.genai import types

from backend.provider_catalog import (
    CHAT_URLS,
    CUSTOM_PROVIDER,
    OPENAI_COMPATIBLE,
)
from backend.outbound import (
    Deadline,
    UpstreamDeadlineExceeded,
    UpstreamResponseTooLarge,
    capped_response_hook,
    deadline_ms,
    max_response_bytes,
)
from backend.security import (
    CustomEndpoint,
    UnsafeBaseUrl,
    host_header,
    parse_custom_base_url,
    pinned_custom_target,
)
from backend.config import (
    OLLAMA_REASONING_EFFORTS,
    Settings,
    is_production,
)


_RETRYABLE = {408, 429, 500, 502, 503, 504}
_STATUSES = {
    "RESOURCE_EXHAUSTED",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "INVALID_ARGUMENT",
    "UNAUTHENTICATED",
    "PERMISSION_DENIED",
    "NOT_FOUND",
    "INTERNAL",
    "UNKNOWN",
    "CANCELLED",
}
# OpenAI-dialect `error.code` / Anthropic `error.type` values worth keeping in
# a diagnostic. They are fixed vendor tokens (never user text), so they are
# safe to log, and they tell "the model is gone" apart from "wrong URL", which
# share HTTP 404.
_UPSTREAM_CODES = {
    "model_not_found",
    "model_decommissioned",
    "unknown_url",
    "not_found_error",
    "invalid_api_key",
    "insufficient_quota",
    "rate_limit_exceeded",
}
_MODEL_GONE_CODES = {"model_not_found", "model_decommissioned"}
_DELAY = re.compile(r"^(?:\d+(?:\.\d+)?)(?:s)?$")


@dataclass(frozen=True)
class ProviderDiagnostic:
    role: str
    model: str
    endpoint: str
    http_status: int | None
    provider_status: str | None
    category: str
    retry_after_seconds: float | None
    duration_ms: float
    elapsed_ms: float
    attempts: int

    def to_dict(self) -> dict[str, str | int | float | None]:
        return asdict(self)


@dataclass(frozen=True)
class ProviderResult:
    text: str
    input_tokens: int
    output_tokens: int
    candidates_tokens: int | None = None
    thoughts_tokens: int | None = None
    total_tokens: int | None = None
    usage_complete: bool = True
    attempts: int = 1
    # Provider-reported stop reason (e.g. "stop", "length"). Internal only:
    # not serialized into API responses or telemetry.
    finish_reason: str | None = None
    # Provider-reported prompt-cache telemetry (None = not reported).
    cached_input_tokens: int | None = None
    cache_creation_tokens: int | None = None


class ProviderFailure(Exception):
    def __init__(
        self,
        category: str,
        usage: ProviderResult | None = None,
        diagnostic: ProviderDiagnostic | None = None,
    ):
        self.category = category
        self.usage = usage
        self.diagnostic = diagnostic
        super().__init__(category)


_OLLAMA_CHAT_HTTP_FAILURES = frozenset(
    {
        "connection_failed",
        "timeout",
        "provider_unavailable",
        "model_not_found",
    }
)


# category -> (our HTTP status, upstream status shown to the user, hint). The
# hint is a fixed string: provider error bodies are never forwarded, so neither
# keys nor stack traces can leak through it.
_UPSTREAM_HINTS: dict[str, tuple[int, int, str]] = {
    "authentication_failed": (401, 401, "invalid API key"),
    "rate_limited": (429, 429, "rate limit or quota exceeded"),
    "quota_exhausted": (429, 429, "rate limit or quota exceeded"),
    "provider_unavailable": (
        503,
        503,
        "model temporarily overloaded — try switching models",
    ),
    "timeout": (504, 504, "provider timed out — try again or switch models"),
    "model_not_found": (
        502,
        404,
        "model not available for this key — pick another model",
    ),
    "invalid_request": (502, 400, "provider rejected the request"),
    "connection_failed": (502, 502, "could not reach the provider"),
    "empty_response": (502, 502, "provider returned an empty response"),
    "missing_api_key": (422, 401, "API key missing"),
}


def upstream_failure_error(
    config: Settings,
    category: str,
    diagnostic: dict | None = None,
) -> tuple[int, dict[str, str | int | None]]:
    """Safe, structured error for a failed hosted-provider (BYOK) main call."""
    category = safe_failure_category(category)
    http_status, upstream, hint = _UPSTREAM_HINTS[category]
    diag_status = (diagnostic or {}).get("http_status")
    if type(diag_status) is int and 400 <= diag_status <= 599:
        upstream = diag_status
    label = (diagnostic or {}).get("provider_status")
    if category == "provider_unavailable" and upstream == 503:
        label = label if label in _STATUSES else "UNAVAILABLE"
    else:
        label = None
    message = f"{upstream}{' ' + label if label else ''}: {hint}"
    return http_status, {
        "code": "upstream_error",
        "message": message,
        "provider": config.main_provider,
        "model": _model_label(config.main_model),
        "category": category,
        "upstream_status": upstream,
    }


def chat_main_provider_http_error(
    config: Settings, provider_status: str
) -> tuple[int, dict[str, str]] | None:
    """Map a failed vexel main-LLM arm to an HTTP error for chat, when applicable."""
    if not provider_status.startswith("failed:"):
        return None
    category = safe_failure_category(provider_status.removeprefix("failed:"))
    if config.main_provider != "ollama":
        return None
    if category not in _OLLAMA_CHAT_HTTP_FAILURES:
        return None
    code = (
        "model_not_found"
        if category == "model_not_found"
        else "provider_unavailable"
    )
    base = (config.ollama_base_url or "").strip() or "http://localhost:11434/v1"
    model = config.main_model
    if category == "model_not_found":
        message = (
            f"Ollama does not have model '{model}' available. "
            f"Run `ollama pull {model}` or choose another model."
        )
    elif category == "connection_failed":
        message = (
            f"Cannot reach Ollama at {base}. "
            "Start Ollama (for example `ollama serve`) and verify the URL."
        )
    elif category == "timeout":
        message = (
            f"Ollama at {base} timed out waiting for model '{model}'. "
            "Check that Ollama is running and the model is loaded."
        )
    else:
        message = (
            f"Ollama is unavailable at {base}. "
            f"Start Ollama and ensure model '{model}' is ready."
        )
    return (
        503,
        {
            "code": code,
            "message": message,
            "provider": "ollama",
            "model": model,
            "category": category,
        },
    )


def safe_failure_category(category: str) -> str:
    return (
        category
        if category
        in (
            "missing_api_key",
            "empty_response",
            "timeout",
            "model_not_found",
            "authentication_failed",
            "rate_limited",
            "quota_exhausted",
            "invalid_request",
            "connection_failed",
            "provider_unavailable",
        )
        else "provider_unavailable"
    )


class LLMProvider(Protocol):
    def complete(
        self, prompt: str, api_key: str | None = None, json_mode: bool = False
    ) -> ProviderResult: ...


def _retry_delay(error: Exception) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    values: list[object] = []
    if headers is not None:
        values.append(headers.get("retry-after"))
    details = getattr(error, "details", None)
    body = details.get("error", details) if isinstance(details, dict) else {}
    records = body.get("details", []) if isinstance(body, dict) else []
    if isinstance(records, list):
        for record in records:
            if isinstance(record, dict) and str(
                record.get("@type", "")
            ).endswith("RetryInfo"):
                values.append(record.get("retryDelay"))
    parsed = []
    for value in values:
        if isinstance(value, (int, float)) or (
            isinstance(value, str)
            and len(value) <= 20
            and _DELAY.fullmatch(value)
        ):
            try:
                seconds = float(str(value).removesuffix("s"))
                if 0 <= seconds < float("inf"):
                    parsed.append(seconds)
            except (ValueError, OverflowError):
                logging.exception("Unexpected error")
                continue
    return max(parsed) if parsed else None


def _exhausted(error: Exception) -> bool:
    details = getattr(error, "details", None)
    body = details.get("error", details) if isinstance(details, dict) else {}
    records = body.get("details", []) if isinstance(body, dict) else []
    if isinstance(records, list):
        for record in records:
            if not isinstance(record, dict):
                continue
            metadata = record.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}
            scope = " ".join(
                str(value).lower()
                for value in (
                    record.get("reason", ""),
                    metadata.get("quotaId", ""),
                    metadata.get("quotaMetric", ""),
                )
            )
            if any(
                word in scope
                for word in ("perday", "per_day", "daily", "rpd", "billing")
            ):
                return True
    message = getattr(error, "message", "")
    return isinstance(message, str) and any(
        phrase in message.lower()
        for phrase in (
            "current quota",
            "billing details",
            "daily quota",
            "quota exhausted",
        )
    )


def _classification(error: Exception) -> tuple[int | None, str | None, str]:
    code = getattr(error, "code", getattr(error, "status_code", None))
    code = code if type(code) is int and 100 <= code <= 599 else None
    raw_status = getattr(error, "status", None)
    status = (
        raw_status
        if isinstance(raw_status, str)
        and (raw_status in _STATUSES or raw_status in _UPSTREAM_CODES)
        else None
    )
    if status in _MODEL_GONE_CODES:
        # Groq answers 404 model_not_found for a retired model, but has also
        # used 400 model_decommissioned: either way the model is unavailable.
        category = "model_not_found"
    elif code == 429:
        category = "quota_exhausted" if _exhausted(error) else "rate_limited"
    elif code in (408, 504) or isinstance(
        error, (TimeoutError, httpx.TimeoutException)
    ):
        category = "timeout"
    elif code in (401, 403):
        category = "authentication_failed"
    elif code == 404:
        category = "model_not_found"
    elif code == 400:
        category = "invalid_request"
    elif isinstance(error, httpx.ConnectError):
        category = "connection_failed"
    elif (
        "timeout" in type(error).__name__.lower()
        or "deadline" in type(error).__name__.lower()
    ):
        category = "timeout"
    else:
        category = "provider_unavailable"
    return code, status, category


class GeminiProvider:
    def __init__(self, config: Settings, role: Literal["main", "analyzer"]):
        if role not in ("main", "analyzer"):
            raise ValueError("Invalid provider role")
        self.config = config
        self.role = role
        self.model = (
            config.gemini_main_model
            if role == "main"
            else config.analyzer_model
        )

    def complete(
        self, prompt: str, api_key: str | None = None, json_mode: bool = False
    ) -> ProviderResult:
        if json_mode != (self.role == "analyzer"):
            raise ValueError("Provider role does not match request type")
        if api_key is not None:
            key = api_key
        elif self.role == "main" and is_production():
            # The server-funded Gemini key is for the analyzer only. A main
            # Gemini call in production must carry the caller's own key.
            raise ProviderFailure("missing_api_key")
        else:
            key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise ProviderFailure("missing_api_key")
        started = time.perf_counter()
        client = None
        try:
            client = genai.Client(
                api_key=key,
                http_options=types.HttpOptions(
                    # google-genai 3.x defaults to v1 and 2.x to v1beta; pin
                    # v1beta so the endpoint does not drift with the SDK.
                    api_version="v1beta",
                    timeout=self.config.timeout_ms,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            for attempt in range(1, self.config.gemini_max_attempts + 1):
                call_started = time.perf_counter()
                try:
                    response = client.models.generate_content(
                        model=self.model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            temperature=0,
                            max_output_tokens=2048 if json_mode else 512,
                            response_mime_type="application/json"
                            if json_mode
                            else "text/plain",
                        ),
                    )
                    if not response.text:
                        raise ProviderFailure("empty_response")
                    usage = response.usage_metadata
                    candidates = (
                        int(usage.candidates_token_count or 0)
                        if usage
                        else None
                    )
                    thoughts = (
                        int(usage.thoughts_token_count or 0) if usage else None
                    )
                    total = int(usage.total_token_count or 0) if usage else None
                    return ProviderResult(
                        text=response.text,
                        attempts=attempt,
                        input_tokens=int(usage.prompt_token_count or 0)
                        if usage
                        else 0,
                        output_tokens=(candidates or 0) + (thoughts or 0),
                        candidates_tokens=candidates,
                        thoughts_tokens=thoughts,
                        total_tokens=total,
                        cached_input_tokens=_optional_int(
                            getattr(usage, "cached_content_token_count", None)
                        ),
                        usage_complete=bool(
                            attempt == 1
                            and usage
                            and usage.prompt_token_count is not None
                            and usage.candidates_token_count is not None
                            and usage.total_token_count is not None
                        ),
                    )
                except ProviderFailure:
                    logging.warning("provider empty_response")
                    raise
                except Exception as error:
                    code, status, category = _classification(error)
                    delay = _retry_delay(error)
                    diagnostic = ProviderDiagnostic(
                        role=self.role,
                        model=self.model
                        if re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", self.model)
                        else "invalid_model",
                        endpoint="Gemini generateContent",
                        http_status=code,
                        provider_status=status,
                        category=category,
                        retry_after_seconds=delay,
                        duration_ms=round(
                            (time.perf_counter() - call_started) * 1000, 4
                        ),
                        elapsed_ms=round(
                            (time.perf_counter() - started) * 1000, 4
                        ),
                        attempts=attempt,
                    )
                    logging.warning(
                        "provider diagnostic %s", diagnostic.to_dict()
                    )
                    if (
                        attempt >= self.config.gemini_max_attempts
                        or (
                            code not in _RETRYABLE
                            and not (code is None and category == "timeout")
                        )
                        or category == "quota_exhausted"
                        or delay is not None
                        and delay > 5
                    ):
                        raise ProviderFailure(
                            category, diagnostic=diagnostic
                        ) from None
                    time.sleep(
                        delay
                        if delay is not None
                        else min(
                            5.0,
                            0.25 * 2 ** (attempt - 1) + random.uniform(0, 0.15),
                        )
                    )
            raise ProviderFailure("provider_unavailable")
        except ProviderFailure:
            raise
        except Exception as error:
            code, status, category = _classification(error)
            diagnostic = ProviderDiagnostic(
                role=self.role,
                model=self.model
                if re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", self.model)
                else "invalid_model",
                endpoint="Gemini generateContent",
                http_status=code,
                provider_status=status,
                category=category,
                retry_after_seconds=None,
                duration_ms=round((time.perf_counter() - started) * 1000, 4),
                elapsed_ms=round((time.perf_counter() - started) * 1000, 4),
                attempts=0,
            )
            logging.warning("provider diagnostic %s", diagnostic.to_dict())
            raise ProviderFailure(category, diagnostic=diagnostic) from None
        finally:
            if client is not None:
                close = getattr(client, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        logging.warning("provider client_close_failed")


_OLLAMA_MODEL_LABEL = re.compile(r"[A-Za-z0-9_.:/-]{1,120}")
_LOCAL_OLLAMA_HOSTS = {"localhost", "127.0.0.1", "::1"}


def _model_label(model: str) -> str:
    return model if _OLLAMA_MODEL_LABEL.fullmatch(model) else "invalid_model"


def ollama_chat_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if (
        parsed.scheme not in {"http", "https"}
        or host not in _LOCAL_OLLAMA_HOSTS
        or not cleaned.endswith("/v1")
    ):
        raise ValueError("Ollama base URL must be a local /v1 address")
    return cleaned + "/chat/completions"


def _optional_int(value: object) -> int | None:
    if type(value) is bool or not isinstance(value, (int, float, str)):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    if number < 0:
        return None
    return number


class _OllamaStatus(Exception):
    def __init__(
        self,
        code: int,
        message: str,
        headers: object,
        details: dict,
        status: str | None = None,
    ):
        self.code = code
        self.status = status
        self.message = message
        self.response = type("ResponseHeaders", (), {"headers": headers})()
        self.details = details
        super().__init__("ollama_http_status")


class OllamaProvider:
    """Local OpenAI-compatible Ollama adapter. It does not call Gemini."""

    def __init__(
        self,
        config: Settings,
        role: Literal["main", "analyzer"],
        *,
        request_max_tokens: int | None = None,
        request_reasoning_effort: str | None = None,
        request_timeout_ms: int | None = None,
    ):
        if role != "main":
            raise ValueError("Ollama provider is only the local main LLM")
        model = (config.ollama_model or "").strip()
        if not model:
            raise ValueError("Ollama model must be nonempty")
        if request_max_tokens is not None and request_max_tokens < 1:
            raise ValueError("request_max_tokens must be positive")
        if request_reasoning_effort is not None:
            effort = request_reasoning_effort.strip().lower()
            if effort not in OLLAMA_REASONING_EFFORTS:
                raise ValueError(
                    "request_reasoning_effort must be one of "
                    + ", ".join(OLLAMA_REASONING_EFFORTS)
                )
            request_reasoning_effort = effort
        if request_timeout_ms is not None:
            request_timeout_ms = max(10000, min(120000, request_timeout_ms))
        self.config = config
        self.role = role
        self.model = model
        self.url = ollama_chat_url(config.ollama_base_url)
        self._request_max_tokens = request_max_tokens
        self._request_reasoning_effort = request_reasoning_effort
        self._request_timeout_ms = request_timeout_ms

    def complete(
        self, prompt: str, api_key: str | None = None, json_mode: bool = False
    ) -> ProviderResult:
        if json_mode:
            raise ValueError("Provider role does not match request type")
        return self._complete_chat(
            [{"role": "user", "content": prompt}],
            api_key=api_key,
        )

    def complete_chat_messages(
        self,
        messages: list[dict[str, str]],
        api_key: str | None = None,
    ) -> ProviderResult:
        if api_key is not None:
            raise ValueError("Ollama provider does not accept api_key")
        return self._complete_chat(messages, api_key=None)

    def _complete_chat(
        self,
        messages: list[dict[str, str]],
        *,
        api_key: str | None,
    ) -> ProviderResult:
        started = time.perf_counter()
        client = None
        max_tokens = (
            self._request_max_tokens
            if self._request_max_tokens is not None
            else 512
        )
        reasoning_effort = (
            self._request_reasoning_effort
            if self._request_reasoning_effort is not None
            else self.config.ollama_reasoning_effort
        )
        payload: dict[str, object] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        # Ollama-only: reasoning models share max_tokens between hidden
        # reasoning and visible text; "low" keeps room for the answer.
        if reasoning_effort != "off":
            payload["reasoning_effort"] = reasoning_effort
        timeout_ms = (
            self._request_timeout_ms
            if self._request_timeout_ms is not None
            else self.config.timeout_ms
        )
        try:
            client = httpx.Client(
                timeout=httpx.Timeout(timeout_ms / 1000),
                trust_env=False,
            )
            for attempt in range(1, self.config.gemini_max_attempts + 1):
                call_started = time.perf_counter()
                try:
                    response = client.post(
                        self.url,
                        headers={"Content-Type": "application/json"},
                        json=payload,
                    )
                    if response.status_code >= 400:
                        details: dict = {}
                        message = ""
                        try:
                            body = response.json()
                        except Exception:
                            body = None
                        if isinstance(body, dict):
                            error_body = body.get("error", body)
                            if isinstance(error_body, dict):
                                details = error_body
                                raw_message = error_body.get("message", "")
                                message = (
                                    raw_message
                                    if isinstance(raw_message, str)
                                    else ""
                                )
                        raise _OllamaStatus(
                            response.status_code,
                            message,
                            response.headers,
                            details,
                        )
                    body = response.json()
                    choices = body.get("choices") if isinstance(body, dict) else None
                    message = (
                        choices[0].get("message", {})
                        if isinstance(choices, list)
                        and choices
                        and isinstance(choices[0], dict)
                        else {}
                    )
                    text = message.get("content") if isinstance(message, dict) else None
                    finish_reason = (
                        choices[0].get("finish_reason")
                        if isinstance(choices, list)
                        and choices
                        and isinstance(choices[0], dict)
                        and isinstance(choices[0].get("finish_reason"), str)
                        else None
                    )
                    usage = body.get("usage") if isinstance(body, dict) else None
                    prompt_tokens = completion_tokens = total_tokens = None
                    reasoning_tokens = None
                    if isinstance(usage, dict):
                        prompt_tokens = _optional_int(
                            usage.get("prompt_tokens", usage.get("input_tokens"))
                        )
                        completion_tokens = _optional_int(
                            usage.get(
                                "completion_tokens", usage.get("output_tokens")
                            )
                        )
                        total_tokens = _optional_int(usage.get("total_tokens"))
                        details = usage.get("completion_tokens_details")
                        if not isinstance(details, dict):
                            details = usage.get("output_tokens_details")
                        if isinstance(details, dict):
                            reasoning_tokens = _optional_int(
                                details.get("reasoning_tokens")
                            )
                        if reasoning_tokens is None:
                            reasoning_tokens = _optional_int(
                                usage.get("reasoning_tokens")
                            )
                    result = ProviderResult(
                        text=text if isinstance(text, str) else "",
                        attempts=attempt,
                        input_tokens=prompt_tokens or 0,
                        output_tokens=completion_tokens or 0,
                        candidates_tokens=completion_tokens,
                        thoughts_tokens=reasoning_tokens,
                        total_tokens=total_tokens,
                        usage_complete=bool(
                            attempt == 1
                            and prompt_tokens is not None
                            and completion_tokens is not None
                            and total_tokens is not None
                        ),
                        finish_reason=finish_reason,
                    )
                    if not isinstance(text, str) or not text.strip():
                        # Same classification as before, but the usage Ollama
                        # really reported is kept on the failure.
                        raise ProviderFailure(
                            "empty_response",
                            usage=result if result.usage_complete else None,
                        )
                    return result
                except ProviderFailure:
                    logging.warning("provider empty_response")
                    raise
                except Exception as error:
                    code, status, category = _classification(error)
                    delay = _retry_delay(error)
                    diagnostic = ProviderDiagnostic(
                        role=self.role,
                        model=_model_label(self.model),
                        endpoint="Ollama chat completions",
                        http_status=code,
                        provider_status=status,
                        category=category,
                        retry_after_seconds=delay,
                        duration_ms=round(
                            (time.perf_counter() - call_started) * 1000, 4
                        ),
                        elapsed_ms=round(
                            (time.perf_counter() - started) * 1000, 4
                        ),
                        attempts=attempt,
                    )
                    logging.warning(
                        "provider diagnostic %s", diagnostic.to_dict()
                    )
                    if (
                        attempt >= self.config.gemini_max_attempts
                        or (
                            code not in _RETRYABLE
                            and not (code is None and category == "timeout")
                        )
                        or category == "quota_exhausted"
                        or delay is not None
                        and delay > 5
                    ):
                        raise ProviderFailure(
                            category, diagnostic=diagnostic
                        ) from None
                    time.sleep(
                        delay
                        if delay is not None
                        else min(
                            5.0,
                            0.25 * 2 ** (attempt - 1) + random.uniform(0, 0.15),
                        )
                    )
            raise ProviderFailure("provider_unavailable")
        except ProviderFailure:
            raise
        except Exception as error:
            code, status, category = _classification(error)
            diagnostic = ProviderDiagnostic(
                role=self.role,
                model=_model_label(self.model),
                endpoint="Ollama chat completions",
                http_status=code,
                provider_status=status,
                category=category,
                retry_after_seconds=None,
                duration_ms=round((time.perf_counter() - started) * 1000, 4),
                elapsed_ms=round((time.perf_counter() - started) * 1000, 4),
                attempts=0,
            )
            logging.warning("provider diagnostic %s", diagnostic.to_dict())
            raise ProviderFailure(category, diagnostic=diagnostic) from None
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    logging.warning("provider client_close_failed")


_REASONING_MODEL_PREFIXES = ("o1", "o3", "o4", "gpt-5")


class _HttpChatProvider:
    """Shared single-prompt HTTP adapter for hosted providers (BYOK).

    The caller's key goes only into the request header of the fixed official
    endpoint. It is never logged, put in a diagnostic, or kept on the instance.
    """

    endpoint_label = "chat completions"

    def __init__(
        self,
        config: Settings,
        role: Literal["main", "analyzer"],
        url: str,
    ):
        if role != "main":
            raise ValueError("Hosted chat providers are only the main LLM")
        model = (config.main_model or "").strip()
        if not model:
            raise ValueError("Main model must be nonempty")
        self.config = config
        self.role = role
        self.model = model
        self.url = url

    # -- subclass hooks -------------------------------------------------
    def _request(self, prompt: str, key: str) -> tuple[dict, dict]:
        raise NotImplementedError

    def _parse(self, body: dict) -> tuple[str, int | None, int | None, str | None]:
        raise NotImplementedError

    def _cache_usage(self, body: dict) -> tuple[int | None, int | None]:
        """(cached input tokens, cache-creation tokens) as the provider reports."""
        return None, None

    def _post(
        self, client: "httpx.Client", headers: dict, payload: dict
    ) -> "httpx.Response":
        return client.post(self.url, headers=headers, json=payload)

    # -------------------------------------------------------------------
    def complete(
        self, prompt: str, api_key: str | None = None, json_mode: bool = False
    ) -> ProviderResult:
        if json_mode:
            raise ValueError("Provider role does not match request type")
        key = (api_key or "").strip()
        if not key:
            raise ProviderFailure("missing_api_key")
        started = time.perf_counter()
        headers, payload = self._request(prompt, key)
        per_operation = self.config.timeout_ms / 1000
        # One wall-clock budget for every attempt, backoff and body download;
        # the hook caps each response body as it streams in (outbound.py).
        deadline = Deadline(deadline_ms() / 1000)
        client = httpx.Client(
            timeout=httpx.Timeout(per_operation),
            trust_env=False,
            follow_redirects=False,
            event_hooks={"response": [capped_response_hook(max_response_bytes(), deadline)]},
        )
        try:
            for attempt in range(1, self.config.gemini_max_attempts + 1):
                call_started = time.perf_counter()
                try:
                    client.timeout = deadline.timeout(per_operation)
                    response = self._post(client, headers, payload)
                    if response.status_code >= 400:
                        raise self._status_error(response)
                    body = response.json()
                    text, prompt_tokens, completion_tokens, finish = self._parse(
                        body if isinstance(body, dict) else {}
                    )
                    total = (
                        prompt_tokens + completion_tokens
                        if prompt_tokens is not None
                        and completion_tokens is not None
                        else None
                    )
                    cached, created = self._cache_usage(
                        body if isinstance(body, dict) else {}
                    )
                    result = ProviderResult(
                        text=text,
                        attempts=attempt,
                        cached_input_tokens=cached,
                        cache_creation_tokens=created,
                        input_tokens=prompt_tokens or 0,
                        output_tokens=completion_tokens or 0,
                        candidates_tokens=completion_tokens,
                        total_tokens=total,
                        usage_complete=bool(attempt == 1 and total is not None),
                        finish_reason=finish,
                    )
                    if not text.strip():
                        raise ProviderFailure(
                            "empty_response",
                            usage=result if result.usage_complete else None,
                        )
                    return result
                except ProviderFailure:
                    raise
                except Exception as error:  # noqa: BLE001
                    code, status, category = _classification(error)
                    delay = _retry_delay(error)
                    diagnostic = ProviderDiagnostic(
                        role=self.role,
                        model=_model_label(self.model),
                        endpoint=self.endpoint_label,
                        http_status=code,
                        provider_status=status,
                        category=category,
                        retry_after_seconds=delay,
                        duration_ms=round(
                            (time.perf_counter() - call_started) * 1000, 4
                        ),
                        elapsed_ms=round(
                            (time.perf_counter() - started) * 1000, 4
                        ),
                        attempts=attempt,
                    )
                    # Category and numbers only; never the exception text.
                    logging.warning("provider diagnostic %s", diagnostic.to_dict())
                    if (
                        attempt >= self.config.gemini_max_attempts
                        or (
                            code not in _RETRYABLE
                            and not (code is None and category == "timeout")
                            and category != "connection_failed"
                        )
                        or category == "quota_exhausted"
                        or (delay is not None and delay > 5)
                        or isinstance(error, UpstreamResponseTooLarge)
                        or deadline.remaining() <= 0
                    ):
                        raise ProviderFailure(
                            category, diagnostic=diagnostic
                        ) from None
                    try:
                        deadline.sleep(
                            delay
                            if delay is not None
                            else min(
                                5.0,
                                0.25 * 2 ** (attempt - 1) + random.uniform(0, 0.15),
                            )
                        )
                    except UpstreamDeadlineExceeded:
                        raise ProviderFailure("timeout", diagnostic=diagnostic) from None
            raise ProviderFailure("provider_unavailable")
        finally:
            try:
                client.close()
            except Exception:  # noqa: BLE001
                logging.warning("provider client_close_failed")

    @staticmethod
    def _status_error(response: "httpx.Response") -> _OllamaStatus:
        details: dict = {}
        message = ""
        try:
            body = response.json()
        except Exception:  # noqa: BLE001
            body = None
        if isinstance(body, dict):
            error_body = body.get("error", body)
            if isinstance(error_body, dict):
                details = error_body
                raw_message = error_body.get("message", "")
                message = raw_message if isinstance(raw_message, str) else ""
                # OpenAI-style hard quota errors are not worth retrying.
                if error_body.get("code") == "insufficient_quota":
                    message = (message + " billing details").strip()
        raw_code = details.get("code") or details.get("type")
        status = raw_code if isinstance(raw_code, str) and raw_code in _UPSTREAM_CODES else None
        return _OllamaStatus(
            response.status_code, message, response.headers, details, status
        )


class OpenAICompatibleProvider(_HttpChatProvider):
    """Every OpenAI-dialect host in the catalog (OpenAI, Groq, OpenRouter, xAI,
    Perplexity, Hugging Face, Fireworks, NVIDIA, Cerebras, Together, DeepSeek,
    Moonshot, DashScope, MiniMax, SiliconFlow, Mistral, Cohere, SambaNova) plus
    the caller-supplied "custom" endpoint.

    For "custom" the base URL was validated at the API boundary; it is parsed
    again here and the connection is pinned to a freshly verified public
    address on every attempt (SSRF / DNS-rebinding protection). The Bearer key
    only ever goes in the request header.
    """

    def __init__(
        self,
        config: Settings,
        role: Literal["main", "analyzer"],
        kind: str | None = None,
    ):
        kind = kind or config.main_provider
        self._endpoint: CustomEndpoint | None = None
        if kind == CUSTOM_PROVIDER:
            try:
                self._endpoint = parse_custom_base_url(config.custom_base_url or "")
            except UnsafeBaseUrl:
                raise ValueError("Custom provider needs a valid https base_url") from None
            url = f"{self._endpoint.base_url}/chat/completions"
        elif kind in OPENAI_COMPATIBLE:
            url = CHAT_URLS[kind]
        else:
            raise ValueError("Provider is not OpenAI-compatible")
        super().__init__(config, role, url)
        self.kind = kind
        self.endpoint_label = f"{kind} chat completions"

    def _post(
        self, client: "httpx.Client", headers: dict, payload: dict
    ) -> "httpx.Response":
        if self._endpoint is None:
            return super()._post(client, headers, payload)
        try:
            address, host = pinned_custom_target(self._endpoint)
        except UnsafeBaseUrl:
            raise ProviderFailure("invalid_request") from None
        literal = f"[{address}]" if ":" in address else address
        # Connect to the verified address; Host and SNI keep the real name so
        # TLS certificate validation still applies to the intended host. An
        # IPv6 literal host is bracketed in Host, bare in SNI.
        return client.post(
            f"https://{literal}{self._endpoint.path}/chat/completions",
            headers={**headers, "Host": host_header(host)},
            json=payload,
            extensions={"sni_hostname": host},
        )

    def _request(self, prompt: str, key: str) -> tuple[dict, dict]:
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        if self.kind == "openai" and self.model.lower().startswith(
            _REASONING_MODEL_PREFIXES
        ):
            # Reasoning models reject max_tokens/temperature and spend part of
            # the budget on hidden reasoning.
            payload["max_completion_tokens"] = 2048
        else:
            payload["max_tokens"] = 1024
            payload["temperature"] = 0
        return (
            {
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            payload,
        )

    def _cache_usage(self, body: dict) -> tuple[int | None, int | None]:
        details = _usage_dict(body).get("prompt_tokens_details")
        cached = (
            _optional_int(details.get("cached_tokens"))
            if isinstance(details, dict)
            else None
        )
        return cached, None

    def _parse(self, body: dict) -> tuple[str, int | None, int | None, str | None]:
        choices = body.get("choices")
        first = choices[0] if isinstance(choices, list) and choices else {}
        first = first if isinstance(first, dict) else {}
        message = first.get("message")
        text = message.get("content") if isinstance(message, dict) else None
        finish = first.get("finish_reason")
        usage = body.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        return (
            text if isinstance(text, str) else "",
            _optional_int(usage.get("prompt_tokens")),
            _optional_int(usage.get("completion_tokens")),
            finish if isinstance(finish, str) else None,
        )


def _usage_dict(body: dict) -> dict:
    usage = body.get("usage")
    return usage if isinstance(usage, dict) else {}


class AnthropicProvider(_HttpChatProvider):
    """Anthropic Messages API."""

    endpoint_label = "anthropic messages"

    def __init__(self, config: Settings, role: Literal["main", "analyzer"]):
        super().__init__(config, role, CHAT_URLS["anthropic"])

    def _cache_usage(self, body: dict) -> tuple[int | None, int | None]:
        usage = _usage_dict(body)
        return (
            _optional_int(usage.get("cache_read_input_tokens")),
            _optional_int(usage.get("cache_creation_input_tokens")),
        )

    def _request(self, prompt: str, key: str) -> tuple[dict, dict]:
        return (
            {
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            {
                "model": self.model,
                "max_tokens": 1024,
                "temperature": 0,
                "messages": [{"role": "user", "content": prompt}],
            },
        )

    def _parse(self, body: dict) -> tuple[str, int | None, int | None, str | None]:
        blocks = body.get("content")
        text = "".join(
            b["text"]
            for b in (blocks if isinstance(blocks, list) else [])
            if isinstance(b, dict)
            and b.get("type") == "text"
            and isinstance(b.get("text"), str)
        )
        usage = body.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        stop = body.get("stop_reason")
        return (
            text,
            _optional_int(usage.get("input_tokens")),
            _optional_int(usage.get("output_tokens")),
            stop if isinstance(stop, str) else None,
        )


def main_llm_provider(config: Settings) -> LLMProvider:
    if config.main_provider == "gemini":
        return GeminiProvider(config, "main")
    if config.main_provider == "ollama":
        return OllamaProvider(config, "main")
    if config.main_provider in OPENAI_COMPATIBLE or config.main_provider == CUSTOM_PROVIDER:
        return OpenAICompatibleProvider(config, "main")
    if config.main_provider == "anthropic":
        return AnthropicProvider(config, "main")
    raise ValueError("MAIN_LLM_PROVIDER must be ollama or gemini")


def analyzer_llm_provider(config: Settings) -> GeminiProvider:
    return GeminiProvider(config, "analyzer")

