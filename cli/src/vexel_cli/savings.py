"""Forward accounting of the tokens Vexel kept out of each prompt.

A block trimmed on one turn stays trimmed in every later prompt that still
carries it, so it saves tokens again each time. Each forwarded request is
credited with exactly the trimmed blocks inside it, by what the API did with
that part of the prompt on that request:

* `cache_write`  that part was written to the cache (the turn the block was
                 appended, or a turn after a cache break or expiry)
* `cache_read`   that part was read from the cache
* `uncached_in`  that part was billed as plain input (no caching), or a chat
                 reply did not report its usage

Nothing is extrapolated: a prompt that was never sent is never counted, and a
block that left the history (`/compact`, a rewind, a new conversation) is simply
not in the next request. A message thread sends only its new messages, but the API
reads and bills the whole conversation, so the blocks it holds are credited too.

Which part was read is decided from the API's own numbers. After each
successful turn the ledger remembers how many tokens the cache held up to the
last cached message. A later prompt with the same messages up to that point read
that part if and only if its `cache_read` reaches that many tokens. The
sizes of the blocks themselves use Vexel's approximate counter, so the totals
are estimates (`~`). Only hashes and counts are kept.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Iterable, Sequence

SAVED_KEYS = ("cache_write", "cache_read", "uncached_in")
MAX_CHECKPOINTS = 4096
# The API's count for an identical prefix can differ by a few tokens between requests.
_SLACK_TOKENS = 64


def trimmed_blocks(result: dict[str, Any]) -> list[tuple[int, int, int, bool]]:
    """(message index, block index, tokens saved, replayed) of every block that
    this request carries in trimmed form: new, replayed from prefix state, or held
    by the API as part of a message thread."""
    blocks = [(message, block, saved, True) for message, block, saved in result.get("held_blocks") or ()]
    for d in result.get("decisions") or []:
        saved = int(d.get("original_tokens", 0)) - int(d.get("resulting_tokens", 0))
        if saved > 0:
            blocks.append((int(d.get("message_index", 0)), int(d.get("block_index", 0)), saved,
                           d.get("reason") == "prefix_replay"))
    return blocks


class SavingsLedger:
    def __init__(self, max_checkpoints: int = MAX_CHECKPOINTS) -> None:
        self.max_checkpoints = max_checkpoints
        # (model, chained hash of messages 0..i) -> tokens cached up to and including message i
        self._cached: OrderedDict[tuple[str, str], int] = OrderedDict()

    def __len__(self) -> int:
        return len(self._cached)

    def forget(self, chains: Iterable[str]) -> None:
        """Drop what is known about these histories: they were compacted away."""
        gone = set(chains)
        for key in [key for key in self._cached if key[1] in gone] if gone else ():
            del self._cached[key]

    def credit(
        self,
        result: dict[str, Any],
        usage: dict[str, int],
        *,
        anthropic: bool = True,
        model: str = "",
        chains: Sequence[str] = (),
        breakpoint: tuple[int, int] | None = None,
    ) -> dict[str, int]:
        """Tokens saved on this request, per bucket. `chains[i]` identifies
        messages 0..i as sent; `breakpoint` is the last `cache_control` position
        inside `messages` (None: no message is cached)."""
        saved = dict.fromkeys(SAVED_KEYS, 0)
        read, wrote = usage["cache_read"], usage["cache_write"]
        blocks = trimmed_blocks(result)
        if not anthropic:
            for _, _, tokens, replayed in blocks:
                saved["cache_read" if replayed and read else "uncached_in"] += tokens
            return saved

        read_through, known = -1, False
        for i, chain in enumerate(chains):
            cached = self._cached.get((model, chain))
            if cached is not None:
                known = True
                self._cached.move_to_end((model, chain))
                if cached <= read + _SLACK_TOKENS:
                    read_through = i
        for message, block, tokens, replayed in blocks:
            hit = message <= read_through
            if replayed and not known:
                # First request since a restart: no checkpoint to compare with, so go
                # by whether this prompt was mostly read or mostly rewritten.
                hit = read > 0 and read >= wrote
            if hit and read:
                saved["cache_read"] += tokens
            elif wrote and breakpoint is not None and (message, block) <= tuple(breakpoint):
                saved["cache_write"] += tokens
            else:
                saved["uncached_in"] += tokens

        if breakpoint is not None and read + wrote and breakpoint[0] < len(chains):
            self._cached[(model, chains[breakpoint[0]])] = read + wrote
            self._cached.move_to_end((model, chains[breakpoint[0]]))
            while len(self._cached) > self.max_checkpoints:
                self._cached.popitem(last=False)
        return saved
