"""Provider catalog: key-format detection, curated models, live model probe.

One registry drives detection, the chat adapters and the model allowlists. The
API key is only ever used as a request header for one models-list call; it is
never logged, stored or echoed back.

Only keys with an unambiguous vendor prefix (`AIza`, `AQ.`, `sk-ant-`,
`sk-proj-`, `gsk_`, `sk-or-v1-`, `xai-`, ...) are probed automatically. A key
whose format several vendors share (bare `sk-` + hex/alphanumerics, 64-char
hex, UUIDs, prefixless alphanumerics) is never sent to a guessed vendor: it is
probed only once the user explicitly picks the provider (`override`).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

import httpx

from backend.outbound import Deadline, capped_response_hook

PROBE_TIMEOUT_SECONDS = 4.0
PROBE_DEADLINE_SECONDS = 10.0  # whole probe, however slowly the host answers
PROBE_MAX_RESPONSE_BYTES = 4 * 1024 * 1024  # models lists are well under this


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    label: str
    models: tuple[str, ...]  # curated, preference order; first is the default
    # "openai" = OpenAI chat-completions dialect, otherwise a native adapter.
    dialect: str = "openai"
    base_url: str = ""  # OpenAI-compatible base; chat is {base}/chat/completions
    models_url: str = ""
    auth_check_url: str = ""  # when /models is public (OpenRouter)


def _oa(id: str, label: str, base: str, models: tuple[str, ...], **kw) -> ProviderSpec:
    return ProviderSpec(
        id, label, models, "openai", base, kw.pop("models_url", base + "/models"), **kw
    )


_SPECS = (
    ProviderSpec("ollama", "Ollama (local)", ("gpt-oss:20b",), "ollama"),
    ProviderSpec(
        "gemini",
        "Gemini",
        (
            "gemini-3.5-flash-lite",
            "gemini-3.6-flash",
            "gemini-3.8-flash",
            "gemini-4-hydrogen",
            "gemini-4-neon",
            "gemini-4-carbon",
        ),
        "gemini",
        models_url="https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
    ),
    ProviderSpec(
        "anthropic",
        "Anthropic",
        ("claude-sonnet-4-5", "claude-haiku-4-5", "claude-opus-4-5"),
        "anthropic",
        "https://api.anthropic.com/v1",
        "https://api.anthropic.com/v1/models?limit=100",
    ),
    _oa("openai", "OpenAI", "https://api.openai.com/v1", ("gpt-4o-mini", "gpt-4o", "o4-mini")),
    # Groq shut down llama-3.3-70b-versatile and llama-3.1-8b-instant on
    # 2026-08-16 (404 model_not_found); these are its documented replacements.
    _oa("groq", "Groq", "https://api.groq.com/openai/v1", ("openai/gpt-oss-120b", "openai/gpt-oss-20b")),
    _oa(
        "openrouter",
        "OpenRouter",
        "https://openrouter.ai/api/v1",
        ("anthropic/claude-sonnet-4.5", "openai/gpt-4o-mini", "google/gemini-2.5-flash", "deepseek/deepseek-chat"),
        auth_check_url="https://openrouter.ai/api/v1/auth/key",
    ),
    _oa("xai", "xAI Grok", "https://api.x.ai/v1", ("grok-3-mini", "grok-3")),
    _oa("perplexity", "Perplexity", "https://api.perplexity.ai", ("sonar", "sonar-pro", "sonar-reasoning-pro")),
    _oa(
        "huggingface",
        "Hugging Face",
        "https://router.huggingface.co/v1",
        ("Qwen/Qwen2.5-72B-Instruct", "meta-llama/Llama-3.3-70B-Instruct"),
    ),
    _oa(
        "fireworks",
        "Fireworks AI",
        "https://api.fireworks.ai/inference/v1",
        ("accounts/fireworks/models/llama-v3p3-70b-instruct", "accounts/fireworks/models/deepseek-v3"),
    ),
    _oa(
        "nvidia",
        "NVIDIA NIM",
        "https://integrate.api.nvidia.com/v1",
        ("meta/llama-3.3-70b-instruct", "nvidia/llama-3.1-nemotron-70b-instruct"),
    ),
    _oa("cerebras", "Cerebras", "https://api.cerebras.ai/v1", ("llama-3.3-70b", "llama3.1-8b")),
    _oa(
        "together",
        "Together AI",
        "https://api.together.xyz/v1",
        ("meta-llama/Llama-3.3-70B-Instruct-Turbo", "deepseek-ai/DeepSeek-V3"),
    ),
    # Ambiguous / prefixless formats (best guess, user can switch).
    _oa("deepseek", "DeepSeek", "https://api.deepseek.com/v1", ("deepseek-chat", "deepseek-reasoner")),
    _oa("moonshot", "Moonshot AI (Kimi)", "https://api.moonshot.ai/v1", ("moonshot-v1-8k", "kimi-latest")),
    _oa(
        "dashscope",
        "Alibaba Qwen (DashScope)",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        ("qwen-plus", "qwen-max"),
    ),
    _oa("minimax", "MiniMax", "https://api.minimax.chat/v1", ("MiniMax-Text-01",)),
    _oa(
        "siliconflow",
        "SiliconFlow",
        "https://api.siliconflow.cn/v1",
        ("deepseek-ai/DeepSeek-V3", "Qwen/Qwen2.5-72B-Instruct"),
    ),
    _oa(
        "mistral",
        "Mistral AI",
        "https://api.mistral.ai/v1",
        ("mistral-small-latest", "mistral-large-latest", "codestral-latest"),
    ),
    _oa("cohere", "Cohere", "https://api.cohere.ai/compatibility/v1", ("command-r-plus", "command-r")),
    _oa("sambanova", "SambaNova Cloud", "https://api.sambanova.ai/v1", ("Meta-Llama-3.3-70B-Instruct", "DeepSeek-R1")),
)

REGISTRY: dict[str, ProviderSpec] = {s.id: s for s in _SPECS}

# User-supplied OpenAI-compatible endpoint (base_url + key + model). It is not a
# registry entry: it has no fixed host, so every request is SSRF-checked in
# security.validate_custom_base_url and pinned to the validated address.
CUSTOM_PROVIDER = "custom"

CHAT_PROVIDERS = (*REGISTRY, CUSTOM_PROVIDER)
KEYED_PROVIDERS = tuple(p for p in REGISTRY if p != "ollama")
# Served by OpenAICompatibleProvider (any OpenAI-dialect host in the registry).
OPENAI_COMPATIBLE = tuple(s.id for s in _SPECS if s.dialect == "openai")
# Everything chat can reach over the generic HTTP adapters.
HTTP_PROVIDERS = (*OPENAI_COMPATIBLE, "anthropic", CUSTOM_PROVIDER)

CURATED_MODELS: dict[str, tuple[str, ...]] = {s.id: s.models for s in _SPECS}
CHAT_URLS: dict[str, str] = {
    s.id: (s.base_url + "/messages" if s.dialect == "anthropic" else s.base_url + "/chat/completions")
    for s in _SPECS
    if s.base_url
}

LABELS = {s.id: s.label for s in _SPECS}
LABELS[CUSTOM_PROVIDER] = "Custom OpenAI-compatible"
LABELS["unknown"] = "Unrecognized key format"
LABELS["unsupported"] = "Unsupported for chat"

UNSUPPORTED_MESSAGES = {
    "elevenlabs": "Unsupported for chat (ElevenLabs / Replicate audio-media key)",
    "replicate": "Unsupported for chat (ElevenLabs / Replicate audio-media key)",
    "bedrock": "AWS Bedrock IAM key requires Secret Key + Region (use OpenRouter or Bearer key)",
}

# (provider id, pattern) from most to least specific.
_DISTINCT: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (pid, re.compile(rx))
    for pid, rx in (
        ("anthropic", r"sk-ant-[a-zA-Z0-9_-]{40,120}"),
        ("openai", r"sk-(?:proj|svcacct|admin)-[a-zA-Z0-9_-]{32,}"),
        ("openai", r"sk-[a-zA-Z0-9]{20}T3BlbkFJ[a-zA-Z0-9]{20}"),
        ("gemini", r"AIza[0-9A-Za-z_-]{35}"),
        ("gemini", r"AQ\.[0-9A-Za-z._-]{20,}"),
        ("groq", r"gsk_[a-zA-Z0-9]{48,56}"),
        ("openrouter", r"sk-or-v1-[a-f0-9]{64}"),
        ("xai", r"xai-[a-zA-Z0-9]{48,}"),
        ("perplexity", r"pplx-[a-zA-Z0-9]{48}"),
        ("huggingface", r"hf_[a-zA-Z0-9]{34}"),
        ("fireworks", r"fw_[a-zA-Z0-9]{24,}"),
        ("nvidia", r"nvapi-[a-zA-Z0-9_-]{64}"),
        ("cerebras", r"csk-[a-zA-Z0-9]{48}"),
        ("together", r"tgp_v1_[a-zA-Z0-9_-]{32,}"),
    )
)

# (pattern, default, candidates). Candidates always include the default. These
# formats carry no vendor prefix, so the detected provider is only a guess and
# the key is never probed until the user picks the provider explicitly.
_AMBIGUOUS: tuple[tuple[re.Pattern[str], str, tuple[str, ...]], ...] = (
    (re.compile(r"sk-[a-f0-9]{32}"), "deepseek", ("deepseek", "moonshot", "dashscope", "minimax")),
    # Legacy OpenAI keys are also "sk-" + 48 alphanumerics, so OpenAI is offered too.
    (re.compile(r"sk-[a-zA-Z0-9]{48}"), "siliconflow", ("siliconflow", "moonshot", "openai")),
    (re.compile(r"[a-f0-9]{64}"), "together", ("together",)),  # legacy Together; any 256-bit hex
    (re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"), "sambanova", ("sambanova",)),
    (re.compile(r"[a-zA-Z0-9]{40}"), "cohere", ("cohere",)),
    # Prefixless 32 alphanumerics (Mistral), but not pure hex (any MD5-like token).
    (re.compile(r"(?![a-fA-F0-9]{32}$)[a-zA-Z0-9]{32}"), "mistral", ("mistral",)),
)
AMBIGUOUS_MESSAGE = (
    "This key format is shared by several providers, so it was not sent anywhere. "
    "Choose the provider to verify it."
)

_UNSUPPORTED: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("elevenlabs", re.compile(r"sk_[a-f0-9]{48}")),
    ("replicate", re.compile(r"r8_[a-zA-Z0-9]{37}")),
    ("bedrock", re.compile(r"AKIA[0-9A-Z]{16}")),
)


@dataclass(frozen=True)
class Match:
    provider: str  # a registry id, "ollama", "unsupported" or "unknown"
    candidates: tuple[str, ...] = ()
    message: str | None = None
    # No vendor prefix: `provider` is a guess unless the user chose it.
    ambiguous: bool = False
    chosen: bool = False  # the user explicitly selected `provider` (override)


def match_key(api_key: str | None, override: str | None = None) -> Match:
    """Provider for a key from its format alone (no network)."""
    key = (api_key or "").strip()
    if not key:
        return Match("ollama")
    for pid, rx in _DISTINCT:
        if rx.fullmatch(key):
            return Match(pid)
    for rx, default, candidates in _AMBIGUOUS:
        if rx.fullmatch(key):
            explicit = override in candidates
            return Match(
                override if explicit else default,
                candidates if len(candidates) > 1 else (),
                ambiguous=True,
                chosen=explicit,
            )
    for name, rx in _UNSUPPORTED:
        if rx.fullmatch(key):
            return Match("unsupported", message=UNSUPPORTED_MESSAGES[name])
    return Match("unknown")


def detect_provider(api_key: str | None, override: str | None = None) -> str:
    return match_key(api_key, override).provider


def default_model(provider: str) -> str | None:
    models = CURATED_MODELS.get(provider)
    return models[0] if models else None


def _headers(provider: str, key: str) -> dict[str, str]:
    if provider == "gemini":
        return {"x-goog-api-key": key}
    if provider == "anthropic":
        return {"x-api-key": key, "anthropic-version": "2023-06-01"}
    return {"Authorization": f"Bearer {key}"}


def _live_ids(provider: str, body: object) -> list[str]:
    if not isinstance(body, dict):
        return []
    if provider == "gemini":
        ids = []
        for item in body.get("models", []) or []:
            if not isinstance(item, dict):
                continue
            methods = item.get("supportedGenerationMethods")
            if isinstance(methods, list) and "generateContent" not in methods:
                continue
            name = item.get("name")
            if isinstance(name, str):
                ids.append(name.removeprefix("models/"))
        return ids
    return [
        item["id"]
        for item in body.get("data", []) or []
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    ]


def _available(model: str, live: list[str]) -> bool:
    # Providers list dated snapshots ("claude-sonnet-4-5-20250929",
    # "gpt-4o-2024-08-06") for an alias. Only a date suffix counts, so "gpt-4o"
    # is not mistaken for "gpt-4o-mini".
    pattern = re.compile(re.escape(model) + r"-\d[\d-]*")
    return any(i == model or pattern.fullmatch(i) for i in live)


@dataclass(frozen=True)
class Detection:
    provider: str
    label: str
    valid: bool | None  # True verified, False rejected by provider, None unverified
    default_model: str | None
    models: tuple[str, ...]
    source: str  # "live" | "curated"
    candidates: tuple[str, ...] = ()
    message: str | None = None

    def to_dict(self) -> dict:
        return {
            "provider": self.provider,
            "label": self.label,
            "valid": self.valid,
            "default_model": self.default_model,
            "models": list(self.models),
            "source": self.source,
            "candidates": [
                {"provider": c, "label": LABELS[c]} for c in self.candidates
            ],
            "message": self.message,
        }


def _detection(
    match: Match,
    valid: bool | None,
    models: tuple[str, ...],
    source: str,
) -> Detection:
    return Detection(
        match.provider,
        LABELS[match.provider],
        valid,
        models[0] if models else None,
        tuple(models),
        source,
        match.candidates,
        match.message,
    )


def probe(
    api_key: str | None,
    allowed: dict[str, tuple[str, ...]] | None = None,
    client: httpx.Client | None = None,
    override: str | None = None,
) -> Detection:
    """Detect the provider and, for keyed providers, ask it which models the key
    can use. Falls back to the curated list on any network problem.

    ``allowed`` (provider -> models this server will accept) narrows the result so
    the UI never offers a model that chat would reject.
    """
    match = match_key(api_key, override)
    provider = match.provider
    if provider == "ollama":
        return _detection(match, None, CURATED_MODELS["ollama"], "curated")
    if provider in ("unknown", "unsupported"):
        return _detection(match, False, (), "curated")
    spec = REGISTRY[provider]
    key = (api_key or "").strip()
    pool = tuple(allowed.get(provider, ())) if allowed else ()
    candidates = pool or spec.models
    if match.ambiguous and not match.chosen:
        # Never leak a prefixless key to a vendor we only guessed.
        return Detection(
            match.provider, LABELS[match.provider], None,
            candidates[0] if candidates else None, tuple(candidates), "curated",
            match.candidates, AMBIGUOUS_MESSAGE,
        )
    owned = client is None
    http = client or httpx.Client(
        timeout=httpx.Timeout(PROBE_TIMEOUT_SECONDS),
        trust_env=False,
        follow_redirects=False,
        event_hooks={"response": [capped_response_hook(
            PROBE_MAX_RESPONSE_BYTES, Deadline(PROBE_DEADLINE_SECONDS))]},
    )
    headers = _headers(provider, key)

    def get(url: str) -> httpx.Response | None:
        try:
            return http.get(url, headers=headers)
        except httpx.HTTPError:
            logging.warning("provider probe failed: %s unreachable", provider)
        except Exception:  # noqa: BLE001 - never let a probe surface key material
            logging.warning("provider probe failed: %s error", provider)
        return None

    try:
        if spec.auth_check_url:
            # /models is public on this host, so it cannot validate the key.
            auth = get(spec.auth_check_url)
            if auth is None:
                return _detection(match, None, candidates, "curated")
            if auth.status_code in (401, 403):
                return _detection(match, False, candidates, "curated")
            ok = auth.status_code == 200
            return _detection(match, True if ok else None, candidates, "curated")
        response = get(spec.models_url)
    finally:
        if owned:
            http.close()
    if response is None:
        return _detection(match, None, candidates, "curated")
    if response.status_code in (401, 403):
        return _detection(match, False, candidates, "curated")
    if response.status_code != 200:
        # Includes 404/405 from hosts that do not expose /models (Perplexity).
        logging.warning("provider probe: %s HTTP %s", provider, response.status_code)
        return _detection(match, None, candidates, "curated")
    try:
        live = _live_ids(provider, response.json())
    except ValueError:
        return _detection(match, None, candidates, "curated")
    models = tuple(m for m in candidates if _available(m, live))
    if not models:
        return _detection(match, True, candidates, "curated")
    return _detection(match, True, models, "live")
