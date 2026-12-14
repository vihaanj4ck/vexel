"""v0.3.2 correctness fixes: full token accounting, no negative-savings stubs,
no lossy truncation, error lines protected in `wrap` / text `prune`."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import vexel_cli.cli as cli_mod  # noqa: E402
from vexel_cli.core import (  # noqa: E402
    _anthropic_fixed_tokens,
    _approx_tokens,
    prune_anthropic,
    prune_anthropic_tail,
    prune_messages,
    prune_text,
)
from vexel_cli.offload import find_pointers, read_pointer  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_mod, "STATS_PATH", tmp_path / "stats.json")
    monkeypatch.delenv("VEXEL_OFFLOAD_DIR", raising=False)


# ---- token accounting ------------------------------------------------------------


def _agentic_body() -> dict:
    big_input = {"file_path": "src/app.tsx", "content": "export const x = 1;\n" * 200}
    return {"model": "m", "system": "sys", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "Write the app."}]},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "I should write the file first. " * 50, "signature": "s"},
            {"type": "redacted_thinking", "data": "QUJD" * 500},
            {"type": "tool_use", "id": "t1", "name": "Write", "input": big_input},
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "File written."}]},
    ]}


def test_tool_use_inputs_and_thinking_count_toward_message_size():
    body = _agentic_body()
    assistant = body["messages"][1]
    fixed = _anthropic_fixed_tokens(assistant)
    assert fixed > _approx_tokens(json.dumps(assistant["content"][2]["input"])) * 0.9
    assert fixed >= _approx_tokens(assistant["content"][0]["thinking"]) + 500  # redacted data ~ chars / 4
    for result in (prune_anthropic(body), prune_anthropic_tail(body, [])):
        # The tool_use / thinking blocks dominate the conversation and are counted (equally before and after).
        assert result["before_tokens"] >= fixed + _approx_tokens("Write the app.") + _approx_tokens("File written.")
        assert result["before_tokens"] == result["after_tokens"] and result["saved_pct"] == 0.0


# ---- dedup_min_tokens -----------------------------------------------------------------


@pytest.mark.parametrize("text", ["OK", "Done.", "exit code 0", "No changes."])
def test_tiny_repeats_are_never_expanded_into_longer_stubs(text):
    msgs = [{"role": "user", "content": "go"}]
    for i in range(6):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {"name": "run", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{i}", "content": text})
    result = prune_messages(msgs)
    assert result["after_tokens"] <= result["before_tokens"]
    assert all(m.get("content") in (None, "go", text) for m in result["messages"])
    # Even with dedup_min_tokens=0 a stub is used only when it is shorter than the block.
    assert prune_messages(msgs, dedup_min_tokens=0)["after_tokens"] <= result["before_tokens"]


def test_anthropic_stub_is_only_used_when_shorter():
    body = {"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "go"}]}]}
    for i in range(3):
        body["messages"].append({"role": "assistant", "content": [
            {"type": "tool_use", "id": f"t{i}", "name": "Bash", "input": {}}]})
        body["messages"].append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "content": "OK"}]})
    for kwargs in ({}, {"dedup_min_tokens": 0}):
        result = prune_anthropic(body, **kwargs)
        assert result["after_tokens"] <= result["before_tokens"]
        assert result["messages"] == body["messages"]


# ---- error lines are protected in text pruning -----------------------------------------


def _noisy_log_with_errors() -> str:
    lines = []
    for i in range(400):
        lines.append(f"compiled chunk {i} in {i % 9} ms")
        if i % 50 == 25:
            lines.append(f"ERROR in ./src/module_{i}.ts: Module not found")
    lines += ["Traceback (most recent call last):",
              '  File "build.py", line 12, in main',
              "    run()",
              "RuntimeError: build failed",
              "done"]
    return "\n".join(lines) + "\n"


def _errors(text: str) -> list[str]:
    return [line for line in text.splitlines() if "ERROR" in line or "Traceback" in line
            or line.startswith(("  File", "    run()", "RuntimeError"))]


def test_prune_text_never_drops_distinct_error_lines_by_default():
    log = _noisy_log_with_errors()
    out = prune_text(log, max_lines=20)["pruned"]
    assert _errors(out) == _errors(log)  # all 8 ERROR lines + the whole traceback, in order
    assert "lines omitted" in out and len(out.splitlines()) < len(log.splitlines()) / 4
    # The old behaviour (budget wins) is only used when the original is recoverable.
    lossy = prune_text(log, max_lines=20, protect_errors=False)["pruned"]
    assert len(lossy.splitlines()) <= 20 and len(_errors(lossy)) < len(_errors(log))


def test_repeated_identical_error_lines_are_not_distinct():
    log = "".join(f"noise {i}\n" if i % 10 else "ERROR: retrying connection\n" for i in range(300))
    out = prune_text(log, max_lines=10)["pruned"]
    # 30 copies of one error line: protection keeps it, but adds no copies past the budget.
    assert 1 <= out.count("ERROR: retrying connection") and len(out.splitlines()) <= 10


def test_cli_text_prune_keeps_errors_without_offload(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO(_noisy_log_with_errors()))
    cli_mod.main(["prune", "--max-lines", "20"])
    assert _errors(capsys.readouterr().out) == _errors(_noisy_log_with_errors())


def _script_printing(text: str, exit_code: int = 1) -> list[str]:
    return [sys.executable, "-c",
            f"import sys; sys.stdout.write({text!r}); sys.stdout.flush(); sys.exit({exit_code})"]


def test_wrap_keeps_every_distinct_error_line_without_offload(monkeypatch, capsys):
    log = _noisy_log_with_errors()
    with pytest.raises(SystemExit) as exc:
        cli_mod.main(["wrap", "--max-lines", "20", "--", *_script_printing(log)])
    assert exc.value.code == 1
    out = capsys.readouterr().out.replace("\r\n", "\n")
    assert _errors(out) == _errors(log)
    assert "[Vexel offloaded" not in out


def test_wrap_with_offload_dir_trims_and_appends_a_recoverable_pointer(tmp_path, monkeypatch, capsys):
    log = _noisy_log_with_errors()
    off = tmp_path / "off"
    with pytest.raises(SystemExit) as exc:
        cli_mod.main(["wrap", "--max-lines", "20", "--offload-dir", str(off), "--", *_script_printing(log, 3)])
    assert exc.value.code == 3
    out = capsys.readouterr().out
    pointers = find_pointers(out)
    assert len(pointers) == 1 and read_pointer(pointers[0]).replace("\r\n", "\n") == log
    assert len(out.splitlines()) <= 21  # budget + pointer line
    assert (off / ".gitignore").exists()


def test_wrap_reads_offload_dir_from_env(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VEXEL_OFFLOAD_DIR", str(tmp_path / "env-off"))
    with pytest.raises(SystemExit):
        cli_mod.main(["wrap", "--", *_script_printing(_noisy_log_with_errors(), 0)])
    assert find_pointers(capsys.readouterr().out)
