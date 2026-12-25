"""v0.5.1: no text can make the optimizer slow, and its error rules are the CLI's."""

import inspect
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import optimizer
from backend.api import api
from backend.config import settings
from backend.models import MAX_PRUNE_TEXT_BYTES, ContextItem, PruneRequest
from backend.optimizer import optimize, structural_anchors

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cli" / "src"))
from vexel_cli import core  # noqa: E402

ITEM = 12_000


def payload(unit: str, role: str = "tool") -> list[dict]:
    return [
        {"id": f"i{n}", "role": role, "content": (f"{n} " + unit * ITEM)[:ITEM]}
        for n in range(80)
    ]


def seconds(items: list[dict], enough: float = 0.25) -> float:
    parsed = PruneRequest(items=items).items
    best = 60.0
    for _ in range(3):  # the best of three: other programs also use the machine
        start = time.perf_counter()
        optimize(parsed, settings())
        best = min(best, time.perf_counter() - start)
        if best < enough:
            break
    return best


@pytest.mark.parametrize("unit", ["F", "_"])
def test_a_megabyte_of_one_letter_takes_well_under_half_a_second(unit):
    """32.6 s in v0.5.0: the error pattern began again at every letter."""
    assert seconds(payload(unit)) < 0.5


# Before v0.5.1 most of these took from 15 seconds to minutes per request, in the patterns
# for file locations and exception names, or by counting all items' tokens per item.
@pytest.mark.parametrize("role", ["tool", "assistant"])
@pytest.mark.parametrize(
    "unit",
    ["a.", "a/", "./", "-", "1", "\n", " ", "x ", "```", "xError", "1Error(", ".py:1", 'File "', "token: ", "\x1b["],
)
def test_no_other_input_is_slow_either(unit, role):
    assert seconds(payload(unit, role), enough=1.5) < 2


def test_the_endpoint_answers_quickly():
    with TestClient(api) as client:
        answer = client.post("/v1/prune", json={"items": payload("F")})
    assert answer.status_code == 200 and answer.json()["latency_ms"] < 500


def test_the_text_of_a_request_is_capped():
    wide = [{"id": f"i{n}", "role": "tool", "content": "€" * ITEM} for n in range(28)]
    assert sum(len(i["content"].encode()) for i in wide) > MAX_PRUNE_TEXT_BYTES
    with TestClient(api) as client:
        assert client.post("/v1/prune", json={"items": wide}).status_code == 422
        assert client.post("/v1/prune", json={"items": wide[:27]}).status_code == 200


def test_the_error_rules_are_the_same_as_in_the_cli_package():
    for name in ("ERROR_WORDS_RE", "ERROR_RE", "ANSI_RE"):
        ours, theirs = getattr(optimizer, name), getattr(core, name)
        assert (ours.pattern, ours.flags) == (theirs.pattern, theirs.flags), name
    for name in ("_ERROR_STEMS", "LINE_EDGE_CHARS"):
        assert getattr(optimizer, name) == getattr(core, name), name
    for name in ("clip_line", "clip_lines", "is_error_text"):
        assert inspect.getsource(getattr(optimizer, name)) == inspect.getsource(getattr(core, name)), name


@pytest.mark.parametrize(
    "text, is_error",
    [
        ("ld: undefined reference to `main'", True),
        ("Killed", True),
        ("process exited with code 137", True),
        ("\x1b[31mERROR\x1b[0m boom", True),
        ("raise KeyError", True),
        ("0 failures, 12 tests", False),
        ("all good", False),
        ("x" * 1_990 + " error " + "x" * 5_000, True),  # near an end of a very long line
        ("x" * 5_000 + " error " + "x" * 5_000, False),  # in the middle of one
    ],
)
def test_errors_are_protected(text, is_error):
    item = ContextItem(id="a", role="tool", content=text)
    assert optimizer.features(item)["error"] is is_error


def test_anchors_are_found_as_before():
    text = (
        'File "app/main.py", line 12, in run\n'
        "src/a.py:3:14: E501 and lib\\b.ts:7, .py:1x.py:3 but not a.python3:4\n"
        "pkg.errors.MyError: went   wrong\n1Error(KeyError('k')\nExit: 2\n"
        "```py\nx =  1\n``` and ```unclosed\n"
    )
    assert structural_anchors(text) == [
        "app/main.py:12",
        "src/a.py:3:14",
        "lib\\b.ts:7",
        "1x.py:3",
        "pkg.errors.MyError:went wrong",
        "KeyError:'k')",
        "Exit:2",
        "code:x = 1",
    ]


def test_nothing_is_remembered_after_a_request(monkeypatch):
    calls = []
    monkeypatch.setattr(optimizer, "_encoder", type("E", (), {"encode": lambda _s, t, **_k: calls.append(t) or t.split()})())
    items = [ContextItem(id=str(n), role="assistant", content=f"note {n}") for n in range(20)]
    first = optimize(items, settings())
    counted = len(calls)
    assert optimizer._request_results.get() is None
    assert optimize(items, settings()) == first and len(calls) == 2 * counted
    assert counted < 100  # not once per pair of items
