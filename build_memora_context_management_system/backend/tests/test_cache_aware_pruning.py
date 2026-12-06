"""Cache-aware partitioning and code/stack-trace safe deduplication."""

from difflib import SequenceMatcher

from build_memora_context_management_system.backend.config import Settings
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.optimizer import (
    optimize,
    tokens,
)

SYSTEM = ContextItem(
    id="sys",
    role="system",
    content="You are a coding agent. Never touch files outside src/. api_key=sk-abcdefghijklmnopqrst",
)
TOOLS = ContextItem(
    id="dev-tools",
    role="developer",
    content='Tools: [{"name": "run_tests", "args": {"path": "string"}}, {"name": "read_file"}]',
)
PINNED = ContextItem(
    id="pinned",
    role="user",
    kind="constraint",
    content="Constraint: the public API signature of parse() must not change.",
)


def _observation(n: int) -> ContextItem:
    return ContextItem(
        id=f"obs-{n}",
        role="tool",
        step=n,
        content=(
            f"Observation batch {n}: the dashboard rendered normally. "
            + f"Background filler about layout and spacing for batch {n}. " * 8
        ),
    )


def _turn(n: int) -> list[ContextItem]:
    return [
        ContextItem(id=f"u-{n}", role="user", step=n, content=f"Continue with step {n}."),
        _observation(n),
    ]


def test_immutable_prefix_is_byte_stable_across_multi_turn_compaction():
    config = Settings(epoch_token_threshold=300)
    prefix = [SYSTEM, TOOLS, PINNED]
    history = list(prefix)
    prefix_snapshots = []
    region_by_epoch: dict[int, list[tuple[str, str]]] = {}
    compressed_seen = False

    for n in range(12):
        history += _turn(n)
        result = optimize(history, config)

        assert result.prefix_items == 3
        assert result.prefix_preserved is True
        assert result.cache_safe is True
        assert [d.action for d in result.decisions[:3]] == ["KEEP"] * 3
        assert all(d.reason == "immutable_prefix" for d in result.decisions[:3])
        prefix_snapshots.append(
            [(i.id, i.content.encode()) for i in result.items[:3]]
        )
        compressed_seen |= any(d.action == "COMPRESS" for d in result.decisions)

        # Within one epoch the triaged region must be identical turn to turn.
        triaged = len(result.decisions) - result.epoch_pending_items
        tail_tokens = sum(tokens(i.content) for i in history[3:])
        epoch = tail_tokens // config.epoch_token_threshold
        kept_ids = {d.id for d in result.decisions[:triaged] if d.action != "DROP"}
        region = [(i.id, i.content) for i in result.items if i.id in kept_ids]
        if epoch in region_by_epoch:
            assert region == region_by_epoch[epoch]
        region_by_epoch[epoch] = region

    assert compressed_seen, "the rolling tail should actually be compacted"
    assert all(s == prefix_snapshots[0] for s in prefix_snapshots)
    # Redaction is applied to the prefix deterministically, never truncation.
    assert "[REDACTED]" in prefix_snapshots[0][0][1].decode()
    assert b"Never touch files outside src/." in prefix_snapshots[0][0][1]


def test_epoch_gating_defers_compaction_until_tail_crosses_threshold():
    history = [SYSTEM] + [_observation(n) for n in range(8)]
    tail_tokens = sum(tokens(i.content) for i in history[1:])

    legacy = optimize(history, Settings(epoch_token_threshold=0))
    assert legacy.epoch_pending_items == 0
    assert any(d.action == "COMPRESS" for d in legacy.decisions)
    assert legacy.cache_safe is False  # mutates the tail every turn

    gated = optimize(history, Settings(epoch_token_threshold=tail_tokens + 1))
    assert gated.epoch_pending_items == 8
    assert all(d.action == "KEEP" for d in gated.decisions)
    assert all(d.reason == "epoch_pending" for d in gated.decisions[1:])
    assert gated.cache_safe is True


def _poll(n: int) -> ContextItem:
    return ContextItem(
        id=f"poll-{n}",
        role="tool",
        content=(
            f"Polling build job {n}: still queued behind other jobs in the "
            "shared runner pool, waiting for a free slot to open up right now."
        ),
    )


def test_short_turns_bypass_fuzzy_dedup():
    items = [_poll(1), _poll(2)]
    assert all(tokens(i.content) < 40 for i in items)
    assert all(len(i.content) >= 120 for i in items)  # long enough to be signed

    result = optimize(items, Settings(dedup_min_tokens=40))
    assert [d.action for d in result.decisions] == ["KEEP", "KEEP"]

    # Without the bypass the same pair collapses, proving the bypass is the cause.
    legacy = optimize(items, Settings(dedup_min_tokens=0))
    assert [d.action for d in legacy.decisions] == ["KEEP", "DROP"]


def _trace(line: int, message: str) -> str:
    return (
        "Running pytest for the payments service integration suite\n"
        "Traceback (most recent call last):\n"
        '  File "src/payments/service.py", line 88, in charge\n'
        "    result = gateway.submit(order)\n"
        f'  File "src/payments/gateway.py", line {line}, in submit\n'
        "    response = self._post(payload)\n"
        f"ValueError: {message}\n"
        "Collected 214 tests, 1 errored, run took 3.42s\n"
    )


def test_distinct_stack_traces_with_high_overlap_are_not_collapsed():
    first = _trace(140, "amount must be positive")
    second = _trace(152, "amount must be positive")
    assert SequenceMatcher(None, first, second).ratio() >= 0.9
    assert tokens(first) >= 40  # not passing via the short-turn bypass

    items = [
        ContextItem(id="trace-a", role="tool", kind="error", content=first),
        ContextItem(id="trace-b", role="tool", kind="error", content=second),
    ]
    result = optimize(items, Settings())
    assert [d.action for d in result.decisions] == ["KEEP", "KEEP"]
    assert len(result.items) == 2


def test_distinct_exception_messages_are_not_collapsed():
    items = [
        ContextItem(id="e1", role="tool", kind="error", content=_trace(140, "invalid currency 'USD1'")),
        ContextItem(id="e2", role="tool", kind="error", content=_trace(140, "invalid currency 'USD2'")),
    ]
    result = optimize(items, Settings())
    assert [d.action for d in result.decisions] == ["KEEP", "KEEP"]


def test_same_trace_with_only_timing_noise_still_collapses():
    base = _trace(140, "amount must be positive")
    items = [
        ContextItem(id="r1", role="tool", kind="error", content=base),
        ContextItem(id="r2", role="tool", kind="error", content=base.replace("3.42s", "3.97s")),
    ]
    result = optimize(items, Settings())
    assert [d.action for d in result.decisions] == ["KEEP", "DROP"]


def test_code_blocks_differing_only_in_numbers_are_not_collapsed():
    def block(value: int) -> str:
        return (
            "Applied the following patch to the retry configuration module:\n"
            "```python\n"
            f"RETRY_LIMIT = {value}\n"
            "BACKOFF_SECONDS = 2\n"
            "```\n"
            "The module was reloaded and the worker pool picked up the change "
            "without restarting any of the long-running background consumers."
        )

    items = [
        ContextItem(id="c1", role="tool", content=block(3)),
        ContextItem(id="c2", role="tool", content=block(5)),
    ]
    assert all(tokens(i.content) >= 40 for i in items)
    result = optimize(items, Settings())
    assert [d.action for d in result.decisions] == ["KEEP", "KEEP"]
