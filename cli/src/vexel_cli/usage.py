"""Token usage exactly as the API reports it, in one shape for both routes.

Vexel deliberately has no price list. Prices, tiers and surcharges change with
every model release and most Claude Code users are on a subscription, so a
dollar figure would be stale or meaningless; the API's own token counts are
always exact, for models that do not exist yet too.
"""

from __future__ import annotations

from typing import Any

USAGE_KEYS = ("input", "output", "cache_read", "cache_write", "cache_write_5m", "cache_write_1h")


def _count(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def normalize_usage(raw: Any) -> dict[str, int]:
    """An Anthropic `usage` object as `USAGE_KEYS`. `input` excludes cached tokens."""
    out = dict.fromkeys(USAGE_KEYS, 0)
    if not isinstance(raw, dict):
        return out
    out["input"] = _count(raw.get("input_tokens"))
    out["output"] = _count(raw.get("output_tokens"))
    out["cache_read"] = _count(raw.get("cache_read_input_tokens"))
    out["cache_write"] = _count(raw.get("cache_creation_input_tokens"))
    tiers = raw.get("cache_creation")
    five = one = 0
    if isinstance(tiers, dict):
        five, one = _count(tiers.get("ephemeral_5m_input_tokens")), _count(tiers.get("ephemeral_1h_input_tokens"))
    if five or one:
        out["cache_write"] = max(out["cache_write"], five + one)
        # Writes the breakdown does not cover have the default (5-minute) TTL.
        out["cache_write_5m"], out["cache_write_1h"] = out["cache_write"] - one, one
    else:
        out["cache_write_5m"] = out["cache_write"]
    return out


def usage_from_tap(usage: dict[str, int], *, anthropic: bool = True) -> dict[str, int]:
    """The proxy's compact tap keys (in/out/cache_read/cache_write[_5m|_1h]) as
    `normalize_usage` output. OpenAI counts cached tokens inside `in`; they are
    taken out, so `input` means uncached on both routes."""
    raw: dict[str, Any] = {
        "input_tokens": usage.get("in", 0),
        "output_tokens": usage.get("out", 0),
        "cache_read_input_tokens": usage.get("cache_read", 0),
        "cache_creation_input_tokens": usage.get("cache_write", 0),
    }
    if "cache_write_5m" in usage or "cache_write_1h" in usage:
        raw["cache_creation"] = {
            "ephemeral_5m_input_tokens": usage.get("cache_write_5m", 0),
            "ephemeral_1h_input_tokens": usage.get("cache_write_1h", 0),
        }
    out = normalize_usage(raw)
    if not anthropic:
        out["input"] = max(0, out["input"] - out["cache_read"])
    return out


def fmt_tokens(n: float) -> str:
    """18,400 -> 18.4k, 1,250,000 -> 1.25M."""
    n = float(n)
    if abs(n) >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if abs(n) >= 1_000:
        return f"{n / 1_000:.1f}k"
    return f"{int(n)}"
