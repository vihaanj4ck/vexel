import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

from build_memora_context_management_system.backend.provider_catalog import (
    CHAT_PROVIDERS,
)


def load_local_env(path: Path | None = None) -> bool:
    """Load repository-root .env. Existing process variables stay in place."""
    env_file = (
        Path(path)
        if path is not None
        else Path(__file__).resolve().parents[2] / ".env"
    )
    return load_dotenv(env_file, override=False)


load_local_env()


_CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?i)(\b(?:api[_-]?key|apikey|google[_-]?api[_-]?key|gemini[_-]?api[_-]?key|"
    r"supabase[_-]?key|x-goog-api-key|authorization|access[_-]?token|"
    r"refresh[_-]?token|client[_-]?secret|password|secret|token)\b"
    r"\s*['\"]?\s*[:=]\s*['\"]?\s*)([^\s'\",;}&\]]+)"
)
_BEARER_TOKEN = re.compile(r"(?i)(\bBearer\s+)([A-Za-z0-9._~+/-]+=*)")
_STANDALONE_KEY = re.compile(
    r"\b(?:AIza[A-Za-z0-9_-]+|sk-[A-Za-z0-9_-]{8,}|"
    r"sb_(?:secret|publishable)_[A-Za-z0-9_-]+)\b"
    # Newer Google API key format, e.g. "AQ.<opaque>".
    r"|(?<![A-Za-z0-9_-])AQ\.[A-Za-z0-9_-]{16,}"
)
_ENV_CREDENTIALS = (
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "SUPABASE_KEY",
    "SUPABASE_SECRET_KEY",
    "SUPABASE_SERVICE_ROLE_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def env_get(name: str, default: str | None = None) -> str | None:
    """Read an env var; ``VEXEL_*`` names fall back to legacy ``MEMORA_*``."""
    value = os.getenv(name)
    if value is None and name.startswith("VEXEL_"):
        value = os.getenv("MEMORA_" + name[len("VEXEL_"):])
    return default if value is None else value


_ENVIRONMENTS = ("development", "production")


def app_environment() -> str:
    """VEXEL_ENV: "development" (default) or "production". Typos fail fast."""
    value = (env_get("VEXEL_ENV") or "development").strip().lower()
    if value not in _ENVIRONMENTS:
        raise ValueError("VEXEL_ENV must be development or production")
    return value


def is_production() -> bool:
    return app_environment() == "production"


def env_bool(name: str, default: bool) -> bool:
    raw = env_get(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be a boolean (true/false)")


def env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = env_get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def main_provider_name() -> str:
    name = (os.getenv("MAIN_LLM_PROVIDER") or "ollama").strip().lower()
    if name not in {"ollama", "gemini"}:
        raise ValueError("MAIN_LLM_PROVIDER must be ollama or gemini")
    return name


def _ollama_model_name() -> str:
    return (os.getenv("OLLAMA_LLM_MODEL") or "gpt-oss:20b").strip() or "gpt-oss:20b"


def _active_main_model() -> str:
    explicit = (os.getenv("MAIN_LLM_MODEL") or "").strip()
    if main_provider_name() == "gemini":
        return explicit or "gemini-3.8-flash"
    return _ollama_model_name() if os.getenv("OLLAMA_LLM_MODEL") else (
        explicit or "gpt-oss:20b"
    )


def _gemini_main_model_name() -> str:
    if main_provider_name() == "gemini":
        return _active_main_model()
    return "gemini-3.8-flash"


def _ollama_base_url() -> str:
    return (
        os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434/v1"
    ).strip().rstrip("/")


OLLAMA_REASONING_EFFORTS = ("low", "medium", "high", "off")


def _ollama_reasoning_effort() -> str:
    """Reasoning effort sent to Ollama only. ``off`` omits the parameter, which
    is required for models that do not support thinking (Ollama answers 400)."""
    value = (os.getenv("OLLAMA_REASONING_EFFORT") or "low").strip().lower()
    if value not in OLLAMA_REASONING_EFFORTS:
        raise ValueError(
            "OLLAMA_REASONING_EFFORT must be one of "
            + ", ".join(OLLAMA_REASONING_EFFORTS)
        )
    return value


def _redact_text(value: str) -> str:
    for name in _ENV_CREDENTIALS:
        credential = os.getenv(name, "")
        if len(credential) >= 8:
            value = value.replace(credential, "[REDACTED]")
    value = _BEARER_TOKEN.sub(r"\g<1>[REDACTED]", value)
    value = _CREDENTIAL_ASSIGNMENT.sub(r"\g<1>[REDACTED]", value)
    return _STANDALONE_KEY.sub("[REDACTED]", value)


def _redact_argument(value: object) -> object:
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, bytes):
        return _redact_text(value.decode("utf-8", errors="replace"))
    if isinstance(value, dict):
        return {key: _redact_argument(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_redact_argument(item) for item in value)
    if isinstance(value, list):
        return [_redact_argument(item) for item in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _redact_text(str(value))


class _CredentialFilter(logging.Filter):
    _memora_credential_filter = True

    def filter(self, record: logging.LogRecord) -> bool:
        if getattr(record, "_memora_credential_filtered", False):
            return True
        pathname = record.pathname.replace("\\", "/")
        if record.exc_info is not None and (
            (
                pathname.endswith(
                    "/build_memora_context_management_system/backend/storage.py"
                )
                and record.funcName
                in {"check_schema", "_failure", "_persist", "get", "_read_rows"}
            )
            or (
                pathname.endswith(
                    "/build_memora_context_management_system/backend/provider.py"
                )
                and record.funcName == "complete"
            )
            or (
                pathname.endswith(
                    "/build_memora_context_management_system/backend/optimizer.py"
                )
                and record.funcName == "optimize"
            )
            or (
                pathname.endswith(
                    "/build_memora_context_management_system/backend/engine.py"
                )
                and record.funcName in {"run_pair", "_run_llm_arm"}
            )
            or (
                pathname.endswith(
                    "/build_memora_context_management_system/backend/api.py"
                )
                and record.funcName == "chat"
            )
        ):
            return False
        if record.exc_info is not None or record.exc_text is not None:
            record.msg = "internal_error: unexpected exception"
            record.args = ()
        else:
            record.msg = _redact_text(str(record.msg))
            record.args = _redact_argument(record.args)
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None
        record._memora_credential_filtered = True
        return True


def _install_credential_filter() -> None:
    root = logging.getLogger()
    credential_filter = next(
        (
            item
            for item in root.filters
            if getattr(item, "_memora_credential_filter", False)
        ),
        None,
    )
    if credential_filter is None:
        credential_filter = _CredentialFilter()
        root.addFilter(credential_filter)

    # Parent logger filters are not applied to propagated child records. Intercept
    # at handle so new handlers (including test capture handlers) are protected too.
    current_handle = logging.Logger.handle
    if not getattr(current_handle, "_memora_credential_handle", False):

        def safe_handle(
            self: logging.Logger, record: logging.LogRecord
        ) -> None:
            if not credential_filter.filter(record):
                return
            current_handle(self, record)

        safe_handle._memora_credential_handle = True
        logging.Logger.handle = safe_handle


_install_credential_filter()


@dataclass(frozen=True)
class Settings:
    main_provider: str = field(default_factory=main_provider_name)
    main_model: str = field(default_factory=_active_main_model)
    analyzer_model: str = field(
        default_factory=lambda: (
            env_get("VEXEL_ANALYZER_MODEL") or "gemini-3.5-flash-lite"
        )
    )
    ollama_model: str = field(default_factory=_ollama_model_name)
    ollama_base_url: str = field(default_factory=_ollama_base_url)
    ollama_reasoning_effort: str = field(default_factory=_ollama_reasoning_effort)
    gemini_main_model: str = field(default_factory=_gemini_main_model_name)
    timeout_ms: int = field(
        default_factory=lambda: max(
            10000, min(120000, int(env_get("VEXEL_TIMEOUT_MS", "45000")))
        )
    )
    gemini_max_attempts: int = field(
        default_factory=lambda: min(
            3, max(1, int(env_get("VEXEL_GEMINI_MAX_ATTEMPTS", "2")))
        )
    )
    roi_min_savings: int = max(
        0, int(env_get("VEXEL_ROI_MIN_SAVINGS", "80"))
    )
    roi_min_ratio: float = max(
        0.0, float(env_get("VEXEL_ROI_MIN_RATIO", "2.0"))
    )
    analyzer_estimated_tokens: int = max(
        1, int(env_get("VEXEL_ANALYZER_ESTIMATED_TOKENS", "250"))
    )
    max_analyzer_calls: int = min(
        5, max(0, int(env_get("VEXEL_MAX_ANALYZER_CALLS", "5")))
    )
    # Tail tokens per compaction epoch. 0 = triage the whole tail every turn
    # (legacy behavior); >0 = only the part of the tail below the last epoch
    # boundary is triaged, so earlier output stays byte-stable between epochs.
    epoch_token_threshold: int = max(
        0, int(env_get("VEXEL_EPOCH_TOKEN_THRESHOLD", "0"))
    )
    # Turns shorter than this are never collapsed by fuzzy (signature) dedup.
    dedup_min_tokens: int = max(
        0, int(env_get("VEXEL_DEDUP_MIN_TOKENS", "40"))
    )
    main_input_price_per_million: float | None = None
    main_output_price_per_million: float | None = None
    analyzer_input_price_per_million: float | None = None
    analyzer_output_price_per_million: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "timeout_ms", max(10000, min(120000, self.timeout_ms))
        )
        object.__setattr__(
            self,
            "gemini_max_attempts",
            max(1, min(3, self.gemini_max_attempts)),
        )
        provider = self.main_provider.strip().lower()
        if provider not in CHAT_PROVIDERS:
            raise ValueError("MAIN_LLM_PROVIDER must be ollama or gemini")
        main = self.main_model.strip()
        analyzer = self.analyzer_model.strip().lower()
        if not main:
            raise ValueError("Main model must be nonempty")
        if provider == "gemini" and "flash-lite" in main.lower():
            raise ValueError("Main model must be nonempty and not Flash-Lite")
        if not analyzer or "flash" not in analyzer:
            raise ValueError("Analyzer model must be a Flash model")
        if main.lower() == analyzer:
            raise ValueError("Main and analyzer models must differ")
        object.__setattr__(self, "main_provider", provider)
        object.__setattr__(self, "main_model", main)
        if provider == "gemini":
            object.__setattr__(self, "gemini_main_model", main)
        elif provider == "ollama":
            object.__setattr__(self, "ollama_model", main)
        effort = self.ollama_reasoning_effort.strip().lower()
        if effort not in OLLAMA_REASONING_EFFORTS:
            raise ValueError(
                "OLLAMA_REASONING_EFFORT must be one of "
                + ", ".join(OLLAMA_REASONING_EFFORTS)
            )
        object.__setattr__(self, "ollama_reasoning_effort", effort)
        parsed = urlparse(self.ollama_base_url.strip())
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in {"http", "https"} or host not in _LOCAL_HOSTS:
            raise ValueError("Ollama base URL must stay on localhost")
        object.__setattr__(
            self, "ollama_base_url", self.ollama_base_url.strip().rstrip("/")
        )
        for price in (
            self.main_input_price_per_million,
            self.main_output_price_per_million,
            self.analyzer_input_price_per_million,
            self.analyzer_output_price_per_million,
        ):
            if price is not None and (not 0 <= price < float("inf")):
                raise ValueError("Prices must be finite and nonnegative")


def settings() -> Settings:
    def price(name: str) -> float | None:
        value = os.getenv(name)
        return float(value) if value else None

    return Settings(
        main_input_price_per_million=price("MAIN_LLM_INPUT_PRICE_PER_MILLION"),
        main_output_price_per_million=price(
            "MAIN_LLM_OUTPUT_PRICE_PER_MILLION"
        ),
        analyzer_input_price_per_million=price(
            "VEXEL_ANALYZER_INPUT_PRICE_PER_MILLION"
        ),
        analyzer_output_price_per_million=price(
            "VEXEL_ANALYZER_OUTPUT_PRICE_PER_MILLION"
        ),
    )
