"""Opt-in reversible local offloading for `vexel prune`, plus CLI polish."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
import sys
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import vexel_cli  # noqa: E402
import vexel_cli.cli as cli_mod  # noqa: E402
from vexel_cli.core import prune_messages  # noqa: E402
from vexel_cli.offload import OFFLOAD_MIN_TOKENS, Offloader, read_pointer  # noqa: E402

POINTER = re.compile(r"^\[Vexel offloaded (\d+) tokens -> (.+\.txt)\]$")


def _listing(n: int, reps: int = 80) -> str:
    return f"Listing workspace batch {n}. " + f"entry alpha beta gamma delta {n}. " * reps


def _messages(turns: int = 7) -> list[dict]:
    msgs: list[dict] = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Explore the workspace."},
    ]
    for n in range(turns):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{n}", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"call_{n}", "content": _listing(n)})
    return msgs


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_mod, "STATS_PATH", tmp_path / "stats.json")
    monkeypatch.delenv("VEXEL_OFFLOAD_DIR", raising=False)


# ---- Offloader ------------------------------------------------------------


def test_offloader_writes_content_addressed_file_and_pointer(tmp_path):
    text = _listing(1)
    off = Offloader(tmp_path / "o")
    pointer = off.offload(text, 250)

    digest = hashlib.sha256(text.encode()).hexdigest()[:12]
    match = POINTER.match(pointer)
    assert match and match.group(1) == "250"
    assert Path(match.group(2)) == (tmp_path / "o").resolve() / f"{digest}.txt"
    assert Path(match.group(2)).read_text(encoding="utf-8") == text
    assert read_pointer(pointer) == text
    assert off.offload(text, 250) == pointer  # idempotent: same text, same pointer, no new file
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == [".gitignore", f"{digest}.txt"]


def test_offloader_skips_small_blocks_and_survives_unwritable_dirs(tmp_path):
    off = Offloader(tmp_path / "o")
    assert off.offload("tiny", OFFLOAD_MIN_TOKENS - 1) is None
    assert not (tmp_path / "o").exists()  # lazily created
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert Offloader(blocker / "sub").offload(_listing(1), 500) is None  # falls back, no exception
    assert read_pointer("not a pointer") is None
    assert read_pointer("[Vexel offloaded 5 tokens -> /nope/missing.txt]") is None


# ---- prune_messages -------------------------------------------------------


def test_prune_messages_offloads_compressed_tool_output_and_recovers_it(tmp_path):
    msgs = _messages()
    off = Offloader(tmp_path / "o")
    result = prune_messages(msgs, epoch_token_threshold=0, recency_tail=2, offload=off)

    pointers = [m["content"] for m in result["messages"] if m.get("content", "") and m["content"].startswith("[Vexel offloaded")]
    assert pointers and result["offloaded_blocks"] == len(pointers)
    originals = {_listing(n) for n in range(7)}
    for pointer in pointers:
        assert POINTER.match(pointer) and read_pointer(pointer) in originals
    assert result["after_tokens"] < result["before_tokens"]
    assert any(d["reason"] == "offloaded" and d["action"] == "COMPRESS" for d in result["decisions"])
    # protocol-critical structure is intact
    assert [m["role"] for m in result["messages"]] == [m["role"] for m in msgs]
    assert result["messages"][0] == msgs[0] and result["prefix_preserved"]


def test_prune_messages_without_offload_is_unchanged_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = prune_messages(_messages(), epoch_token_threshold=0, recency_tail=2)
    assert not any("[Vexel offloaded" in (m.get("content") or "") for m in result["messages"])
    assert result["offloaded_blocks"] == 0 and list(tmp_path.iterdir()) == []


def test_small_blocks_are_not_offloaded(tmp_path):
    msgs = _messages()
    for m in msgs:
        if m["role"] == "tool":
            m["content"] = _listing(1, reps=14)  # compressible but < 200 tokens
    off = Offloader(tmp_path / "o")
    result = prune_messages(msgs, epoch_token_threshold=0, recency_tail=2, offload=off)
    assert result["offloaded_blocks"] == 0 and not (tmp_path / "o").exists()


# ---- vexel prune CLI ------------------------------------------------------


def _run(argv, stdin, monkeypatch, capsys):
    import io

    monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))
    cli_mod.main(argv)
    return capsys.readouterr().out


def test_cli_prune_messages_with_offload_dir(tmp_path, monkeypatch, capsys):
    off = tmp_path / "off"
    out = _run(["prune", "--recency-tail", "2", "--offload-dir", str(off)], json.dumps(_messages()), monkeypatch, capsys)
    pruned = json.loads(out)
    pointers = [m["content"] for m in pruned if isinstance(m.get("content"), str) and m["content"].startswith("[Vexel offloaded")]
    assert pointers
    assert read_pointer(pointers[0]) in {_listing(n) for n in range(7)}
    assert all(p.suffix == ".txt" and len(p.stem) == 12 for p in off.iterdir() if p.name != ".gitignore")


def test_cli_prune_text_appends_pointer_and_keeps_pruned_view(tmp_path, monkeypatch, capsys):
    text = "".join(f"line {i} of a very long log output with words\n" for i in range(400))
    off = tmp_path / "off"
    out = _run(["prune", "--offload-dir", str(off)], text, monkeypatch, capsys)
    last = out.rstrip("\n").splitlines()[-1]
    assert POINTER.match(last)
    assert read_pointer(last) == text
    assert "line 399" in out  # pruned tail is still there


def test_offload_dir_defaults_off_and_reads_env(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    out = _run(["prune", "--recency-tail", "2"], json.dumps(_messages()), monkeypatch, capsys)
    assert "[Vexel offloaded" not in out and {p.name for p in tmp_path.iterdir()} == {"stats.json", "stats.json.lock"}

    env_dir = tmp_path / "from-env"
    monkeypatch.setenv("VEXEL_OFFLOAD_DIR", str(env_dir))
    out = _run(["prune", "--recency-tail", "2"], json.dumps(_messages()), monkeypatch, capsys)
    assert "[Vexel offloaded" in out and env_dir.is_dir()


def test_cli_prune_anthropic_body_honours_cache_control(tmp_path, monkeypatch, capsys):
    msgs: list[dict] = [{"role": "user", "content": [{"type": "text", "text": "go"}]}]
    for n in range(7):
        msgs.append({"role": "assistant", "content": [{"type": "tool_use", "id": f"t{n}", "name": "Bash", "input": {}}]})
        result = {"type": "tool_result", "tool_use_id": f"t{n}", "content": _listing(n)}
        if n == 3:
            result["cache_control"] = {"type": "ephemeral"}
        msgs.append({"role": "user", "content": [result]})
    body = {"model": "claude-test", "max_tokens": 10, "system": "sys", "messages": msgs}
    out = _run(["prune", "--recency-tail", "2", "--offload-dir", str(tmp_path / "o")], json.dumps(body), monkeypatch, capsys)
    pruned = json.loads(out)
    assert pruned["system"] == "sys" and len(pruned["messages"]) == len(msgs)
    assert pruned["messages"][:8] == msgs[:8]  # up to and including the cache_control block
    assert any("[Vexel offloaded" in json.dumps(m) for m in pruned["messages"][8:])


def test_proxy_cli_flags(monkeypatch):
    from vexel_cli.offload import PROJECT_OFFLOAD_DIR

    captured: dict = {}
    monkeypatch.setattr(cli_mod, "cmd_proxy", lambda args: captured.update(vars(args)))
    cli_mod.main(["proxy"])  # --target is optional now (Anthropic-only use)
    assert captured["target"] is None and captured["upstream"] == "https://api.anthropic.com"
    # v0.3.2: the proxy offloads by default, inside the project.
    assert Path(captured["offload_dir"]) == PROJECT_OFFLOAD_DIR and captured["no_offload"] is False
    cli_mod.main(["proxy", "--no-offload"])
    assert captured["no_offload"] is True
    monkeypatch.setenv("VEXEL_OFFLOAD_DIR", "/tmp/vx")
    cli_mod.main(["proxy"])
    assert captured["offload_dir"] == "/tmp/vx"
    cli_mod.main(["proxy", "--upstream", "https://gw.test", "--offload-dir", "/x"])
    assert captured["upstream"] == "https://gw.test" and captured["offload_dir"] == "/x"


def test_cmd_proxy_resolves_offload_and_state_dirs(monkeypatch, tmp_path):
    import vexel_cli.proxy as proxy_mod

    calls: list[dict] = []
    monkeypatch.setattr(proxy_mod, "serve", lambda *a, **k: calls.append(k))
    monkeypatch.delenv("VEXEL_STATE_DIR", raising=False)
    cli_mod.main(["proxy"])
    cli_mod.main(["proxy", "--no-offload", "--prefix-state-dir", ""])
    cli_mod.main(["proxy", "--offload-dir", ""])
    assert Path(calls[0]["offload_dir"]) == Path(".vexel") / "offload"
    assert Path(calls[0]["state_dir"]) == Path.home() / ".vexel" / "sessions"
    assert calls[1]["offload_dir"] is None and calls[1]["state_dir"] is None
    assert calls[2]["offload_dir"] is None


def test_default_project_offload_dir_resolves_inside_the_working_directory(monkeypatch, tmp_path):
    from vexel_cli.offload import PROJECT_OFFLOAD_DIR, outside

    monkeypatch.chdir(tmp_path)
    off = Offloader(PROJECT_OFFLOAD_DIR)
    assert off.directory == (tmp_path / ".vexel" / "offload").resolve()
    assert not outside(off.directory, tmp_path) and outside(tmp_path.parent / "elsewhere", tmp_path)
    pointer = off.offload(_listing(1), 300)
    assert str(tmp_path.resolve()) in pointer and read_pointer(pointer) == _listing(1)
    assert (tmp_path / ".vexel" / "offload" / ".gitignore").read_text(encoding="utf-8") == "*\n"


# ---- CLI polish -----------------------------------------------------------


def test_proxy_runtime_deps_are_core_dependencies():
    pyproject = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    deps = re.search(r"^dependencies\s*=\s*\[(.*?)\]", pyproject, re.S | re.M).group(1)
    for name in ("httpx", "starlette", "uvicorn"):
        assert f'"{name}>=' in deps


def test_version_comes_from_package_metadata_with_safe_fallback(monkeypatch, capsys):
    from importlib import metadata

    try:
        expected = metadata.version("vexel-cli")
    except PackageNotFoundError:
        expected = None
    if expected:
        assert vexel_cli.__version__ == expected
        with pytest.raises(SystemExit):
            cli_mod.main(["--version"])
        assert capsys.readouterr().out.strip() == f"vexel {expected}"

    def missing(_name):
        raise PackageNotFoundError

    monkeypatch.setattr(metadata, "version", missing)
    reloaded = importlib.reload(vexel_cli)
    try:
        assert reloaded.__version__ == "0.0.0+unknown"
    finally:
        monkeypatch.undo()
        importlib.reload(vexel_cli)
