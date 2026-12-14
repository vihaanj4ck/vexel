"""Anthropic list prices and API-equivalent cost math (standard library only).

Prices are Anthropic first-party list prices in USD per million tokens
(checked 2026-12). They are what the same traffic would cost on the API;
a Claude subscription bills differently, so every dollar figure Vexel shows
is labelled "API-equivalent".

Cache multipliers are applied to the base input price:

* cache writes: 1.25x for the 5-minute TTL, 2.0x for the 1-hour TTL;
* cache reads: 0.05x on the 5.5 generation (Sonnet 5.5, Opus 5.5, Haiku 5.5),
  0.025x on Fable / Mythos 5.1 and 5.2, 0.1x on everything older.

Model ids are matched by prefix, so versioned or suffixed ids
(`claude-sonnet-5-5-20261001`, `claude-opus-5-5[1m]`,
`us.anthropic.claude-opus-5-5`) resolve to their family. An unknown model is
reported as unpriced rather than guessed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

WRITE_5M = 1.25
WRITE_1H = 2.0


@dataclass(frozen=True)
class ModelPrice:
    label: str
    input: float  # USD per MTok
    output: float  # USD per MTok
    read: float  # cache-read multiplier of `input`
    write_5m: float = WRITE_5M
    write_1h: float = WRITE_1H


# Longest prefix wins; order does not matter.
PRICES: dict[str, ModelPrice] = {
    # current generation
    "claude-fable-5-2": ModelPrice("Fable 5.2", 8.00, 40.00, 0.025),
    "claude-mythos-5-2": ModelPrice("Mythos 5.2", 8.00, 40.00, 0.025),
    "claude-fable-5-1": ModelPrice("Fable 5.1", 10.00, 50.00, 0.025),
    "claude-mythos-5-1": ModelPrice("Mythos 5.1", 10.00, 50.00, 0.025),
    "claude-fable-5": ModelPrice("Fable 5", 10.00, 50.00, 0.1),
    "claude-mythos-5": ModelPrice("Mythos 5", 10.00, 50.00, 0.1),
    "claude-opus-5-5": ModelPrice("Opus 5.5", 4.00, 20.00, 0.05),
    "claude-sonnet-5-5": ModelPrice("Sonnet 5.5", 2.00, 10.00, 0.05),
    "claude-haiku-5-5": ModelPrice("Haiku 5.5", 0.10, 0.50, 0.05),
    # previous generations (cache reads 0.1x)
    "claude-opus-5": ModelPrice("Opus 5", 5.00, 25.00, 0.1),
    "claude-sonnet-5": ModelPrice("Sonnet 5", 2.00, 10.00, 0.1),
    "claude-opus-4-8": ModelPrice("Opus 4.8", 5.00, 25.00, 0.1),
    "claude-opus-4-7": ModelPrice("Opus 4.7", 5.00, 25.00, 0.1),
    "claude-opus-4-6": ModelPrice("Opus 4.6", 5.00, 25.00, 0.1),
    "claude-opus-4-5": ModelPrice("Opus 4.5", 5.00, 25.00, 0.1),
    "claude-opus-4-1": ModelPrice("Opus 4.1", 15.00, 75.00, 0.1),
    "claude-opus-4": ModelPrice("Opus 4", 15.00, 75.00, 0.1),
    "claude-sonnet-4-6": ModelPrice("Sonnet 4.6", 3.00, 15.00, 0.1),
    "claude-sonnet-4-5": ModelPrice("Sonnet 4.5", 3.00, 15.00, 0.1),
    "claude-sonnet-4": ModelPrice("Sonnet 4", 3.00, 15.00, 0.1),
    "claude-haiku-4-5": ModelPrice("Haiku 4.5", 1.00, 5.00, 0.1),
}
_ID = re.compile(r"claude-[a-z0-9-]+")
# `claude-opus-5` must not match `claude-opus-5-5x`: a prefix only counts at a
# version boundary (end of id, `-<8-digit date>`, `[`, `@` or `:`).
_BOUNDARY = re.compile(r"(?:$|-\d{8}|-v\d|[\[@:])")


def price_for(model: Any) -> tuple[str, ModelPrice] | None:
    """(family key, price) for a model id, or None if it is not a known Claude model."""
    if not isinstance(model, str):
        return None
    lowered = model.lower()
    match = _ID.search(lowered)
    if not match:
        return None
    start = match.start()
    best: tuple[str, ModelPrice] | None = None
    for key, price in PRICES.items():
        if lowered.startswith(key, start) and _BOUNDARY.match(lowered, start + len(key)):
            if best is None or len(key) > len(best[0]):
                best = (key, price)
    return best


def normalize_usage(raw: Any) -> dict[str, int]:
    """Anthropic `usage` -> {input, output, cache_read, cache_write, cache_write_5m,
    cache_write_1h}. Missing tier breakdown: every write counts as 5-minute."""
    out = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0, "cache_write_5m": 0, "cache_write_1h": 0}
    if not isinstance(raw, dict):
        return out

    def num(value: Any) -> int:
        return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0

    out["input"] = num(raw.get("input_tokens"))
    out["output"] = num(raw.get("output_tokens"))
    out["cache_read"] = num(raw.get("cache_read_input_tokens"))
    out["cache_write"] = num(raw.get("cache_creation_input_tokens"))
    tiers = raw.get("cache_creation")
    five = one = 0
    if isinstance(tiers, dict):
        five, one = num(tiers.get("ephemeral_5m_input_tokens")), num(tiers.get("ephemeral_1h_input_tokens"))
    if five or one:
        out["cache_write_5m"], out["cache_write_1h"] = five, one
        out["cache_write"] = max(out["cache_write"], five + one)
        # Tokens the breakdown does not cover are priced at the 5-minute rate.
        out["cache_write_5m"] += out["cache_write"] - (five + one)
    else:
        out["cache_write_5m"] = out["cache_write"]
    return out


def usage_from_tap(usage: dict[str, int]) -> dict[str, int]:
    """The proxy's compact tap keys (in/out/cache_read/cache_write[_5m|_1h]) as
    `normalize_usage` output."""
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
    return normalize_usage(raw)


COST_KEYS = ("input", "output", "cache_read", "cache_write_5m", "cache_write_1h", "cache_write", "total")


def cost(usage: dict[str, int], price: ModelPrice) -> dict[str, float]:
    """USD per component for one normalized usage record."""
    per = price.input / 1_000_000
    parts = {
        "input": usage["input"] * per,
        "output": usage["output"] * price.output / 1_000_000,
        "cache_read": usage["cache_read"] * per * price.read,
        "cache_write_5m": usage["cache_write_5m"] * per * price.write_5m,
        "cache_write_1h": usage["cache_write_1h"] * per * price.write_1h,
    }
    parts["cache_write"] = parts["cache_write_5m"] + parts["cache_write_1h"]
    parts["total"] = parts["input"] + parts["output"] + parts["cache_read"] + parts["cache_write"]
    return parts


def write_rate(usage: dict[str, int], price: ModelPrice) -> float:
    """Effective cache-write multiplier of this request (blend of its 5m / 1h writes)."""
    total = usage["cache_write_5m"] + usage["cache_write_1h"]
    if not total:
        return price.write_5m
    return (usage["cache_write_5m"] * price.write_5m + usage["cache_write_1h"] * price.write_1h) / total


def fmt_usd(value: float) -> str:
    """$0.42, $12.30, $0.0031 (small amounts keep two significant digits)."""
    if value == 0:
        return "$0.00"
    if abs(value) < 0.01:
        return f"${value:.4f}"
    return f"${value:,.2f}"


def fmt_tokens(n: float) -> str:
    """18,400 -> 18.4k, 1,250,000 -> 1.25M."""
    n = float(n)
    if abs(n) >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if abs(n) >= 1_000:
        return f"{n / 1_000:.1f}k"
    return f"{int(n)}"
