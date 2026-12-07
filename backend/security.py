"""Application-level security controls for the Vexel API.

Everything here is intentionally small and in-process. It protects a single
instance (the current deployment model); a public deployment should ALSO put a
reverse proxy / API gateway in front that enforces TLS, request size and rate
limits (see DEPLOYMENT.md).
"""

import ipaddress
import math
import os
import re
import socket
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable
from urllib.parse import urlparse

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from backend.provider_catalog import (
    CURATED_MODELS,
    CUSTOM_PROVIDER,
    HTTP_PROVIDERS,
)
from backend.config import (
    env_bool,
    env_get,
    env_int,
    is_production,
)

# --------------------------------------------------------------------------
# Identifier formats (validated BEFORE any storage lookup)
# --------------------------------------------------------------------------

# Session and event IDs are always server-generated lowercase UUID4 strings.
UUID_PATTERN = (
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
_UUID = re.compile(UUID_PATTERN)
# Provider model names: no spaces, slashes beyond org/model, or control chars.
MODEL_NAME_PATTERN = r"^[A-Za-z0-9_.:/-]+$"
_MODEL = re.compile(MODEL_NAME_PATTERN)


def is_valid_uuid(value: object) -> bool:
    return isinstance(value, str) and bool(_UUID.fullmatch(value))


# --------------------------------------------------------------------------
# Model allowlists
# --------------------------------------------------------------------------

# Models Vexel has actually exercised against Gemini.
DEFAULT_GEMINI_MODELS = CURATED_MODELS["gemini"]


def _env_list(name: str) -> list[str]:
    return [p.strip() for p in (env_get(name) or "").split(",") if p.strip()]


def allowed_models(provider: str, operator_default: str) -> tuple[str, ...]:
    """Models a client may request for ``provider``.

    The operator's configured default is always allowed. Extra models come from
    VEXEL_GEMINI_ALLOWED_MODELS / VEXEL_OLLAMA_ALLOWED_MODELS. Gemini falls
    back to the tested defaults; Ollama defaults to the configured model only.
    """
    if provider == "gemini":
        name = "VEXEL_GEMINI_ALLOWED_MODELS"
        # Additive, like every other provider: an operator env value extends
        # the tested defaults instead of silently shrinking the dropdown.
        configured = [*DEFAULT_GEMINI_MODELS, *_env_list(name)]
    elif provider in HTTP_PROVIDERS:
        name = f"VEXEL_{provider.upper()}_ALLOWED_MODELS"
        configured = [*CURATED_MODELS[provider], *_env_list(name)]
    else:
        name = "VEXEL_OLLAMA_ALLOWED_MODELS"
        configured = _env_list(name)
    for model in configured:
        if len(model) > 120 or not _MODEL.fullmatch(model):
            raise ValueError(f"{name} contains an invalid model name")
    return tuple(dict.fromkeys([operator_default, *configured]))


def check_model_allowed(
    provider: str, model: str, operator_default: str
) -> None:
    if provider == CUSTOM_PROVIDER:
        # The caller names their own endpoint, so there is no server-side model
        # list to enforce. The name is still shape-checked.
        if len(model) > 120 or not _MODEL.fullmatch(model):
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "model_not_allowed",
                    "message": "Model name has an invalid format.",
                    "provider": provider,
                },
            )
        return
    allowed = allowed_models(provider, operator_default)
    if model not in allowed:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "model_not_allowed",
                "message": (
                    f"Model '{model[:120]}' is not allowed for {provider}. "
                    f"Allowed models: {', '.join(allowed)}."
                ),
                "provider": provider,
            },
        )


# --------------------------------------------------------------------------
# Custom OpenAI-compatible endpoint (SSRF protection)
# --------------------------------------------------------------------------
#
# The backend makes the outbound request for a caller-supplied URL, so without
# these checks it would be an open proxy into whatever network it runs in
# (cloud metadata at 169.254.169.254, localhost admin ports, RFC1918 services).
#
#   1. Syntax: https only, no credentials/query/fragment, default port only.
#   2. Every address the host resolves to must be globally routable.
#   3. The request is then pinned to one of those addresses (see
#      pinned_custom_target), so a DNS answer that changes between this check
#      and the connection (DNS rebinding) cannot redirect it.
#   4. Redirects are never followed (provider._HttpChatProvider).

CUSTOM_BASE_URL_MAX_LENGTH = 300
_CUSTOM_PORT = 443


class UnsafeBaseUrl(ValueError):
    """The custom base_url is malformed or points somewhere not allowed.

    The message is safe to show to the caller (no resolved addresses).
    """


@dataclass(frozen=True)
class CustomEndpoint:
    base_url: str  # normalized, no trailing slash
    host: str  # lower-case ASCII (IDNA) hostname or IP literal
    path: str  # "" or "/v1"-style prefix; chat is {path}/chat/completions


def _embedded_ipv4(ip: ipaddress.IPv6Address) -> ipaddress.IPv4Address | None:
    """IPv4 address hidden inside an IPv6 one (mapped, 6to4, NAT64)."""
    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    if ip in ipaddress.IPv6Network("2002::/16"):  # 6to4
        return ipaddress.IPv4Address((int(ip) >> 80) & 0xFFFFFFFF)
    if ip in ipaddress.IPv6Network("64:ff9b::/96"):  # NAT64
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return None


def is_public_address(value: str) -> bool:
    """True only for a globally routable unicast address.

    Rejects loopback, link-local (169.254.0.0/16, fe80::/10), RFC1918 and ULA
    private ranges, CGNAT, multicast, unspecified and reserved space, including
    when an IPv4 address is wrapped in an IPv6 one.
    """
    try:
        ip = ipaddress.ip_address(value.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        inner = _embedded_ipv4(ip)
        if inner is not None and not is_public_address(str(inner)):
            return False
    return ip.is_global and not ip.is_multicast


_NUMERIC_LABEL = re.compile(r"(?:0x[0-9a-f]+|[0-9]+)", re.IGNORECASE)


def _is_numeric_host(host: str) -> bool:
    """Integer/hex/octal spellings of an IPv4 address ("2130706433", "0x7f.1",
    "017700000001", "127.1") that resolvers expand to a real address. Only a
    canonical dotted-quad or IPv6 literal is accepted as an IP host."""
    try:
        ipaddress.ip_address(host)
        return False
    except ValueError:
        pass
    return all(_NUMERIC_LABEL.fullmatch(label) for label in host.split("."))


def parse_custom_base_url(raw: str) -> CustomEndpoint:
    """Syntax checks only (no DNS)."""
    value = (raw or "").strip()
    if not value:
        raise UnsafeBaseUrl("base_url is required for a custom provider.")
    if len(value) > CUSTOM_BASE_URL_MAX_LENGTH or any(
        ord(c) < 33 or ord(c) == 127 for c in value
    ):
        raise UnsafeBaseUrl("base_url is too long or contains invalid characters.")
    try:
        parsed = urlparse(value)
        port = parsed.port
    except ValueError:
        raise UnsafeBaseUrl("base_url is not a valid URL.") from None
    if parsed.scheme != "https":
        raise UnsafeBaseUrl("base_url must use https://.")
    if parsed.username or parsed.password or "@" in parsed.netloc:
        raise UnsafeBaseUrl("base_url must not contain credentials.")
    if parsed.params or parsed.query or parsed.fragment:
        raise UnsafeBaseUrl("base_url must not contain a query or fragment.")
    if port not in (None, _CUSTOM_PORT):
        raise UnsafeBaseUrl("base_url must use the default https port (443).")
    host = (parsed.hostname or "").rstrip(".").lower()
    if not host:
        raise UnsafeBaseUrl("base_url must include a host.")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError:
        raise UnsafeBaseUrl("base_url host is not valid.") from None
    if _is_numeric_host(host):
        raise UnsafeBaseUrl("base_url host is not valid.")
    path = parsed.path.rstrip("/")
    if "//" in path or any(seg in (".", "..") for seg in path.split("/")):
        raise UnsafeBaseUrl("base_url path is not valid.")
    shown_host = f"[{host}]" if ":" in host else host
    return CustomEndpoint(f"https://{shown_host}{path}", host, path)


def resolve_public_addresses(
    host: str,
    *,
    resolver: Callable[..., list] | None = None,
) -> list[str]:
    """Resolve ``host`` and require EVERY address to be public.

    One private answer fails the whole host: a record set mixing public and
    internal addresses is exactly what a rebinding attack serves.
    """
    try:
        infos = (resolver or socket.getaddrinfo)(
            host, _CUSTOM_PORT, type=socket.SOCK_STREAM
        )
    except (OSError, UnicodeError):
        raise UnsafeBaseUrl("base_url host could not be resolved.") from None
    addresses = list(dict.fromkeys(info[4][0] for info in infos))
    if not addresses:
        raise UnsafeBaseUrl("base_url host could not be resolved.")
    if not all(is_public_address(a) for a in addresses):
        raise UnsafeBaseUrl(
            "base_url must point to a public host, not a loopback, link-local "
            "or private network address."
        )
    return addresses


def validate_custom_base_url(
    raw: str, *, resolver: Callable[..., list] | None = None
) -> CustomEndpoint:
    """Full check used at the API boundary (syntax + DNS). Blocking: call it
    from a worker thread."""
    endpoint = parse_custom_base_url(raw)
    resolve_public_addresses(endpoint.host, resolver=resolver)
    return endpoint


def pinned_custom_target(
    endpoint: CustomEndpoint,
    *,
    resolver: Callable[..., list] | None = None,
) -> tuple[str, str]:
    """Re-resolve right before connecting and return ``(address, host)``.

    The caller connects to ``address`` and sends ``host`` as Host/SNI, so the
    connection goes to an address that was just verified as public.
    """
    address = resolve_public_addresses(endpoint.host, resolver=resolver)[0]
    return address, endpoint.host


# --------------------------------------------------------------------------
# CORS
# --------------------------------------------------------------------------

_DEV_CORS_ORIGINS = (
    "http://localhost:3000,http://localhost:3001,http://127.0.0.1:3000,"
    "http://127.0.0.1:3001,http://localhost:8000,http://127.0.0.1:8000"
)
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def cors_origins() -> list[str]:
    raw = env_get("VEXEL_CORS_ORIGINS")
    if is_production() and not (raw or "").strip():
        raise ValueError(
            "VEXEL_CORS_ORIGINS must list the exact frontend origin(s) "
            "when VEXEL_ENV=production"
        )
    origins = [o.strip() for o in (raw or _DEV_CORS_ORIGINS).split(",") if o.strip()]
    if is_production():
        for origin in origins:
            parsed = urlparse(origin)
            local_http = parsed.scheme == "http" and parsed.hostname in _LOCAL_HOSTS
            if (
                origin == "*"
                or parsed.scheme not in ("https", "http")
                or (parsed.scheme == "http" and not local_http)
                or not parsed.hostname
                or parsed.path not in ("", "/")
            ):
                raise ValueError(
                    "Production CORS origins must be exact https:// origins "
                    "(no '*', no paths)"
                )
    return [o.rstrip("/") for o in origins]


# --------------------------------------------------------------------------
# Demo / benchmark gating and workload caps
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HeavyLimits:
    demo_enabled: bool
    benchmarks_enabled: bool
    demo_max_steps: int
    benchmark_max_repeats: int
    benchmark_max_steps: int
    max_concurrent: int


def heavy_limits() -> HeavyLimits:
    """Read at request time. Demo/benchmarks are off by default in production."""
    prod = is_production()
    return HeavyLimits(
        demo_enabled=env_bool("VEXEL_ENABLE_DEMO", not prod),
        benchmarks_enabled=env_bool("VEXEL_ENABLE_BENCHMARKS", not prod),
        # Development keeps the models' own maxima (10); production is strict.
        demo_max_steps=env_int("VEXEL_DEMO_MAX_STEPS", 3 if prod else 10, 1, 10),
        benchmark_max_repeats=env_int(
            "VEXEL_BENCHMARK_MAX_REPEATS", 3 if prod else 10, 3, 10
        ),
        benchmark_max_steps=env_int(
            "VEXEL_BENCHMARK_MAX_STEPS", 3 if prod else 10, 1, 10
        ),
        max_concurrent=env_int("VEXEL_MAX_CONCURRENT_HEAVY_RUNS", 1, 1, 4),
    )


def require_enabled(enabled: bool, what: str) -> None:
    if not enabled:
        raise HTTPException(
            status_code=403,
            detail={
                "code": "endpoint_disabled",
                "message": f"{what} is disabled on this deployment.",
            },
        )


def require_within(value: int, cap: int, name: str) -> None:
    if value > cap:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "limit_exceeded",
                "message": f"{name} must be at most {cap} on this deployment.",
            },
        )


# --------------------------------------------------------------------------
# Rate limiting (per client IP, sliding window, single process)
# --------------------------------------------------------------------------

# bucket -> (env var, default "requests/seconds")
RATE_DEFAULTS = {
    "chat": ("VEXEL_RATE_LIMIT_CHAT", "30/60"),
    "sessions": ("VEXEL_RATE_LIMIT_SESSIONS", "20/60"),
    "demo": ("VEXEL_RATE_LIMIT_DEMO", "3/300"),
    "benchmark": ("VEXEL_RATE_LIMIT_BENCHMARK", "2/600"),
    "health": ("VEXEL_RATE_LIMIT_HEALTH", "120/60"),
    "detect": ("VEXEL_RATE_LIMIT_DETECT", "20/60"),
    "prune": ("VEXEL_RATE_LIMIT_PRUNE", "30/60"),
    "read": ("VEXEL_RATE_LIMIT_READ", "120/60"),
}
_MAX_TRACKED_KEYS = 10_000


def parse_rate(name: str, raw: str) -> tuple[int, int]:
    match = re.fullmatch(r"\s*(\d{1,6})\s*/\s*(\d{1,6})\s*", raw)
    if not match or int(match[1]) < 1 or int(match[2]) < 1:
        raise ValueError(f"{name} must look like '30/60' (requests/seconds)")
    return int(match[1]), int(match[2])


def bucket_for(method: str, path: str) -> str | None:
    if method == "OPTIONS":
        return None
    if path == "/v1/health":
        return "health"
    if path == "/v1/chat/completions":
        return "chat"
    if path == "/v1/providers/detect":
        return "detect"
    if path == "/v1/prune":
        return "prune"
    if path == "/v1/sessions" and method == "POST":
        return "sessions"
    if path == "/v1/demo/run":
        return "demo"
    if path == "/v1/benchmarks/run":
        return "benchmark"
    if path.startswith("/v1/"):
        return "read"
    return None


class RateLimiter:
    def __init__(
        self,
        rules: dict[str, tuple[int, int]],
        clock: Callable[[], float] = time.monotonic,
    ):
        self.rules = rules
        self.clock = clock
        self._hits: dict[tuple[str, str], deque[float]] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> "RateLimiter":
        if not env_bool("VEXEL_RATE_LIMIT_ENABLED", True):
            if is_production():
                raise ValueError(
                    "Rate limiting cannot be disabled when VEXEL_ENV=production; "
                    "raise the VEXEL_RATE_LIMIT_* values instead"
                )
            return cls({})
        return cls(
            {
                bucket: parse_rate(name, env_get(name) or default)
                for bucket, (name, default) in RATE_DEFAULTS.items()
            }
        )

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    def check(self, bucket: str, client: str) -> int | None:
        """Record a hit. Returns None if allowed, else seconds until retry."""
        rule = self.rules.get(bucket)
        if rule is None:
            return None
        limit, window = rule
        now = self.clock()
        with self._lock:
            if len(self._hits) > _MAX_TRACKED_KEYS:
                self._prune(now)
            hits = self._hits.setdefault((bucket, client), deque())
            while hits and now - hits[0] >= window:
                hits.popleft()
            if len(hits) >= limit:
                return max(1, math.ceil(hits[0] + window - now))
            hits.append(now)
            return None

    def _prune(self, now: float) -> None:
        for key in list(self._hits):
            window = self.rules.get(key[0], (0, 0))[1]
            hits = self._hits[key]
            while hits and now - hits[0] >= window:
                hits.popleft()
            if not hits:
                del self._hits[key]


def _client_ip(scope: Scope) -> str:
    # scope["client"] is the TCP peer, or the address uvicorn derived from
    # X-Forwarded-For when --proxy-headers / --forwarded-allow-ips trusts the
    # peer. Vexel never parses X-Forwarded-For itself.
    client = scope.get("client")
    return client[0] if client else "unknown"


class RateLimitMiddleware:
    def __init__(self, app: ASGIApp, limiter: RateLimiter):
        self.app = app
        self.limiter = limiter

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] == "http":
            bucket = bucket_for(scope["method"], scope["path"])
            if bucket is not None:
                retry = self.limiter.check(bucket, _client_ip(scope))
                if retry is not None:
                    response = JSONResponse(
                        status_code=429,
                        headers={"Retry-After": str(retry)},
                        content={
                            "error": {
                                "code": "rate_limited",
                                "message": (
                                    "Too many requests. "
                                    f"Try again in {retry} seconds."
                                ),
                            }
                        },
                    )
                    return await response(scope, receive, send)
        await self.app(scope, receive, send)


# --------------------------------------------------------------------------
# Request body limit (does not buffer oversized bodies)
# --------------------------------------------------------------------------


def _too_large(limit: int) -> dict:
    return {
        "code": "request_too_large",
        "message": f"Request exceeds {limit // 1024} KiB",
    }


class BodyLimitMiddleware:
    """Rejects by Content-Length up front and counts streamed/chunked bytes,
    so an oversized body is cut off after at most one chunk past the limit."""

    def __init__(self, app: ASGIApp, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.max_bytes:
            response = JSONResponse(
                status_code=413, content={"error": _too_large(self.max_bytes)}
            )
            return await response(scope, receive, send)

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    # Handled by the app's HTTPException handler as a 413.
                    raise HTTPException(
                        status_code=413, detail=_too_large(self.max_bytes)
                    )
            return message

        await self.app(scope, limited_receive, send)


# --------------------------------------------------------------------------
# Security headers
# --------------------------------------------------------------------------

_PERMISSIONS_POLICY = (
    "camera=(), microphone=(), geolocation=(), payment=(), usb=(), "
    "interest-cohort=()"
)


class SecurityHeadersMiddleware:
    """Response hardening for the JSON API. Interactive docs (development only)
    live outside /v1/ and keep their own scripts, so the strict CSP and
    no-store caching are scoped to API paths."""

    def __init__(self, app: ASGIApp, production: bool, hsts_max_age: int):
        self.app = app
        self.production = production
        self.hsts_max_age = hsts_max_age

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        api_path = scope["path"].startswith("/v1/")

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers.setdefault("X-Content-Type-Options", "nosniff")
                headers.setdefault("Referrer-Policy", "no-referrer")
                headers.setdefault("Permissions-Policy", _PERMISSIONS_POLICY)
                if api_path:
                    headers.setdefault(
                        "Content-Security-Policy",
                        "default-src 'none'; frame-ancestors 'none'",
                    )
                    headers.setdefault("Cache-Control", "no-store")
                if self.production and self.hsts_max_age > 0:
                    headers.setdefault(
                        "Strict-Transport-Security",
                        f"max-age={self.hsts_max_age}",
                    )
            await send(message)

        await self.app(scope, receive, send_with_headers)
