from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.provider_catalog import (
    CHAT_PROVIDERS,
)
from backend.security import (
    MODEL_NAME_PATTERN,
    UUID_PATTERN,
)


# All text of one /v1/prune request, in UTF-8. Holds 80 full items of plain ASCII, and
# does not grow with VEXEL_MAX_REQUEST_BYTES: the endpoint needs no key or session.
MAX_PRUNE_TEXT_BYTES = 1_000_000


class ContextItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_.:-]+$")
    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str = Field(min_length=1, max_length=12000)
    kind: Literal["message", "constraint", "error", "file", "observation"] = (
        "message"
    )
    step: int = Field(default=0, ge=0, le=100000)


class Decision(BaseModel):
    id: str
    action: Literal["KEEP", "COMPRESS", "DROP"]
    reason: str
    score: float = Field(ge=0, le=1)
    original_tokens: int = Field(ge=0)
    resulting_tokens: int = Field(ge=0)


class Optimization(BaseModel):
    items: list[ContextItem]
    decisions: list[Decision]
    before_tokens: int
    after_tokens: int
    analyzer_calls: int = 0
    analyzer_input_tokens: int = 0
    analyzer_output_tokens: int = 0
    analyzer_total_tokens: int = 0
    analyzer_latency_ms: float = 0.0
    analyzer_cost_usd: float | None = None
    analyzer_usage_status: str = "not_attempted"
    analyzer_diagnostic: dict[str, str | int | float | None] | None = None
    roi_eligible: bool = False
    roi_status: str = "not_evaluated"
    # Cache-aware partitioning telemetry.
    prefix_items: int = 0
    # Every prefix item was kept with its (redacted) content unchanged.
    prefix_preserved: bool = True
    # Tail mutations are deterministic and confined to epoch boundaries, so a
    # provider prefix cache over earlier output stays valid between epochs.
    cache_safe: bool = False
    epoch_pending_items: int = 0
    status: str


class SessionCreate(BaseModel):
    label: str = Field(default="Untitled session", min_length=1, max_length=100)


class ChatRequest(BaseModel):
    # Server-generated UUID; rejected before any storage lookup if malformed.
    session_id: str = Field(pattern=UUID_PATTERN, max_length=36)
    items: list[ContextItem] = Field(min_length=1, max_length=80)
    optimize: bool = True
    use_analyzer: bool = True
    provider: Literal[CHAT_PROVIDERS] | None = None
    api_key: str | None = Field(
        default=None, min_length=8, max_length=512, exclude=True
    )
    # Only for provider "custom": the caller's OpenAI-compatible endpoint. It is
    # SSRF-validated (https, public address) before any request is made.
    base_url: str | None = Field(default=None, max_length=300)
    comparison_enabled: bool | None = None
    # Must also be on the server allowlist (security.check_model_allowed).
    main_model: str | None = Field(
        default=None, min_length=1, max_length=120, pattern=MODEL_NAME_PATTERN
    )

    @field_validator("items")
    @classmethod
    def unique_ids(cls, items: list[ContextItem]) -> list[ContextItem]:
        if len({item.id for item in items}) != len(items):
            raise ValueError("Context item IDs must be unique")
        return items


class PruneRequest(BaseModel):
    """Keyless deterministic prune: no provider, no session, nothing stored."""

    model_config = ConfigDict(extra="forbid")
    items: list[ContextItem] = Field(min_length=1, max_length=80)

    @field_validator("items")
    @classmethod
    def unique_ids(cls, items: list[ContextItem]) -> list[ContextItem]:
        if len({item.id for item in items}) != len(items):
            raise ValueError("Context item IDs must be unique")
        if sum(len(i.content.encode("utf-8", "replace")) for i in items) > MAX_PRUNE_TEXT_BYTES:
            raise ValueError(f"Items exceed {MAX_PRUNE_TEXT_BYTES} bytes of text")
        return items


class ProviderDetectRequest(BaseModel):
    # Never logged, stored or returned; excluded from any dump.
    api_key: str | None = Field(
        default=None, max_length=512, exclude=True, repr=False
    )
    # Switch between candidate providers for an ambiguous key format.
    provider_override: str | None = Field(
        default=None, max_length=32, pattern=r"^[a-z0-9]+$"
    )


class DemoRequest(BaseModel):
    task_id: str = "null-config-crash"
    execution_mode: Literal["deterministic", "llm"] = "deterministic"
    max_steps: int = Field(default=3, ge=1, le=10)
    use_analyzer: bool = True
    attempt_llm: bool = True
    api_key: str | None = Field(
        default=None, min_length=8, max_length=512, exclude=True
    )


class BenchmarkRequest(BaseModel):
    repeats: int = Field(default=3, ge=3, le=10)
    execution_mode: Literal["deterministic", "llm"] = "deterministic"
    max_steps: int = Field(default=3, ge=1, le=10)
    use_analyzer: bool = True
    attempt_llm: bool = False
    api_key: str | None = Field(
        default=None, min_length=8, max_length=512, exclude=True
    )
