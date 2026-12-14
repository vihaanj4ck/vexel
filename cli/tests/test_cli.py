"""Tests for the vexel CLI — zero external dependencies beyond pytest."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path
from unittest import mock

import pytest

CLI_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CLI_ROOT / "src"))

from vexel_cli.core import prune_messages, prune_text


# ── prune_text ───────────────────────────────────────────────────────────

class TestPruneText:
    def test_collapse_consecutive_duplicates(self):
        text = "line A\n" * 20 + "line B\n"
        result = prune_text(text)
        assert result["pruned"].count("line A") == 1
        assert "line B" in result["pruned"]
        assert result["dropped_blocks"] > 0

    def test_stack_frame_dedup(self):
        frame = '  File "app.py", line 10, in main\n    raise ValueError("boom")\n'
        text = "Traceback:\n" + frame * 5 + "ValueError: boom\n"
        result = prune_text(text)
        assert result["pruned"].count('File "app.py"') == 1
        assert "ValueError: boom" in result["pruned"]

    def test_preserves_error_header(self):
        body = "\n".join(f"verbose line {i}" for i in range(200))
        text = "ERROR: critical failure\n" + body
        result = prune_text(text, max_lines=10)
        assert "ERROR: critical failure" in result["pruned"]

    def test_preserves_exit_code(self):
        lines = [f"log {i}" for i in range(200)]
        lines[0] = "exited with code 1"
        text = "\n".join(lines)
        result = prune_text(text, max_lines=10)
        assert "exited with code 1" in result["pruned"]

    def test_preserves_file_paths(self):
        lines = [f"noise {i}" for i in range(200)]
        lines[2] = " src/main.py:42 some info"
        text = "\n".join(lines)
        result = prune_text(text, max_lines=10)
        assert "src/main.py" in result["pruned"]

    def test_max_lines_respected(self):
        text = "\n".join(f"line {i}" for i in range(500))
        result = prune_text(text, max_lines=20)
        assert result["pruned"].count("\n") <= 20

    def test_telemetry_fields(self):
        result = prune_text("hello world\nhello world\n")
        assert "before_tokens" in result
        assert "after_tokens" in result
        assert "saved_pct" in result
        assert isinstance(result["saved_pct"], float)

    def test_never_redacts_content(self):
        # Redaction would corrupt source code; it is for log lines only (C10).
        text = "password = hash_password(raw)\napi_key=os.environ['KEY']\n"
        result = prune_text(text)
        assert result["pruned"] == text
        assert "[REDACTED]" not in result["pruned"]

    def test_empty_input(self):
        result = prune_text("")
        assert result["pruned"] == ""
        assert result["saved_pct"] == 0.0


# ── prune_messages ───────────────────────────────────────────────────────

class TestPruneMessages:
    def test_keeps_user_messages(self):
        msgs = [
            {"role": "user", "content": "Hello, how are you?"},
            {"role": "user", "content": "What is 2+2?"},
        ]
        result = prune_messages(msgs)
        assert len(result["messages"]) == 2
        assert all(d["action"] == "KEEP" for d in result["decisions"])

    def test_drops_exact_duplicate_tool(self):
        line = "output line A " * 20  # >= dedup_min_tokens (40)
        msgs = [{"role": "tool", "content": line}, {"role": "tool", "content": line}]
        result = prune_messages(msgs)
        assert len(result["messages"]) == 1
        assert result["decisions"][1]["action"] == "DROP"

    def test_tiny_duplicates_are_kept_below_dedup_min_tokens(self):
        msgs = [{"role": "tool", "content": "OK"}, {"role": "tool", "content": "OK"}]
        assert [d["action"] for d in prune_messages(msgs)["decisions"]] == ["KEEP", "KEEP"]
        assert prune_messages(msgs, dedup_min_tokens=0)["decisions"][1]["action"] == "DROP"

    def test_long_tool_output_is_never_truncated_without_offload(self):
        long = "Some long first sentence. " + "verbose filler. " * 100
        msgs = [{"role": "tool", "content": long}, *({"role": "tool", "content": f"t{i}"} for i in range(5))]
        result = prune_messages(msgs, recency_tail=0)
        assert result["decisions"][0]["action"] == "KEEP"
        assert result["messages"][0]["content"] == long

    def test_keeps_error_in_tool(self):
        msgs = [{"role": "tool", "content": "Traceback: something failed badly", "kind": "error"}]
        result = prune_messages(msgs)
        assert result["decisions"][0]["action"] == "KEEP"

    def test_keeps_system_messages(self):
        msgs = [{"role": "system", "content": "You are a helpful assistant."}]
        result = prune_messages(msgs)
        assert result["decisions"][0]["action"] == "KEEP"

    def test_telemetry_shape(self):
        result = prune_messages([{"role": "user", "content": "hi"}])
        assert "before_tokens" in result
        assert "after_tokens" in result
        assert "saved_pct" in result
        assert "decisions" in result
        assert "messages" in result


# ── CLI entry point ──────────────────────────────────────────────────────

class TestCLIEntryPoint:
    def test_prune_from_stdin(self, tmp_path):
        from vexel_cli.cli import main
        import io

        text = "dup\n" * 50
        with mock.patch("sys.stdin", io.StringIO(text)), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
             mock.patch("vexel_cli.cli.STATS_PATH", tmp_path / "stats.json"):
            main(["prune"])
        assert out.getvalue().count("dup") == 1

    def test_prune_json_flag(self, tmp_path):
        from vexel_cli.cli import main
        import io

        text = "line\n" * 10
        with mock.patch("sys.stdin", io.StringIO(text)), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
             mock.patch("vexel_cli.cli.STATS_PATH", tmp_path / "stats.json"):
            main(["prune", "--json"])
        data = json.loads(out.getvalue())
        assert "before_tokens" in data

    def test_prune_file(self, tmp_path):
        from vexel_cli.cli import main
        import io

        f = tmp_path / "input.txt"
        f.write_text("hello\nhello\nhello\nworld\n", encoding="utf-8")
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
             mock.patch("vexel_cli.cli.STATS_PATH", tmp_path / "stats.json"):
            main(["prune", str(f)])
        assert out.getvalue().count("hello") == 1
        assert "world" in out.getvalue()

    def test_hook_post_tool_passthrough(self, tmp_path):
        from vexel_cli.cli import main
        import io

        payload = json.dumps({"tool_response": "short"})
        with mock.patch("sys.stdin", io.StringIO(payload)), \
             mock.patch("vexel_cli.cli.STATS_PATH", tmp_path / "stats.json"):
            with pytest.raises(SystemExit) as exc:
                main(["hook-post-tool"])
            assert exc.value.code == 0

    def test_hook_post_tool_is_a_silent_noop(self, tmp_path):
        # Deprecated: hooks left by v0.3.0 must exit 0 without emitting an
        # (unsupported) updatedToolOutput reply.
        from vexel_cli.cli import main
        import io

        long = "verbose line\n" * 500
        payload = json.dumps({"hook_event_name": "PostToolUse", "tool_response": long})
        with mock.patch("sys.stdin", io.StringIO(payload)), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
             mock.patch("vexel_cli.cli.STATS_PATH", tmp_path / "stats.json"):
            with pytest.raises(SystemExit) as exc:
                main(["hook-post-tool"])
        assert exc.value.code == 0 and out.getvalue() == ""

    def test_install_creates_files(self, tmp_path, monkeypatch):
        from vexel_cli.cli import main
        import io

        # Never touch the developer's real ~/.cursor or ~/.claude.
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            main(["install", "--target", "all", "--global"])
        assert "Cursor" in out.getvalue() and "Claude Code" in out.getvalue()
        assert "vexel proxy" in out.getvalue()
        assert not (tmp_path / ".cursor" / "rules" / "vexel.mdc").exists()  # no always-on rule
        assert (tmp_path / ".cursor" / "skills" / "vexel" / "SKILL.md").exists()
        assert (tmp_path / ".claude" / "skills" / "vexel" / "SKILL.md").exists()
        # No unverifiable hooks are installed.
        assert not (tmp_path / ".cursor" / "hooks.json").exists()
        assert not (tmp_path / ".claude" / "settings.json").exists()

    def test_install_cursor_only(self, tmp_path, monkeypatch):
        from vexel_cli.cli import main
        import io

        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            main(["install", "--global", "--target", "cursor"])
        assert "Cursor" in out.getvalue()
        assert not (tmp_path / ".cursor" / "rules" / "vexel.mdc").exists()
        assert (tmp_path / ".cursor" / "skills" / "vexel" / "SKILL.md").exists()
        assert not (tmp_path / ".cursor" / "hooks.json").exists()

    def test_install_claude_only(self, tmp_path, monkeypatch):
        from vexel_cli.cli import main
        import io

        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            main(["install", "--global", "--target", "claude"])
        assert "Claude Code" in out.getvalue()
        assert (tmp_path / ".claude" / "skills" / "vexel" / "SKILL.md").exists()
        assert not (tmp_path / ".claude" / "settings.json").exists()

    def test_install_no_overwrite(self, tmp_path, monkeypatch):
        from vexel_cli.cli import main
        import io

        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        rule_path = tmp_path / ".cursor" / "rules" / "vexel.mdc"
        rule_path.parent.mkdir(parents=True)
        rule_path.write_text("USER CONTENT", encoding="utf-8")
        skill_path = tmp_path / ".claude" / "skills" / "vexel" / "SKILL.md"
        skill_path.parent.mkdir(parents=True)
        skill_path.write_text("MY OWN SKILL", encoding="utf-8")
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            main(["install", "--global", "--target", "all"])
        assert rule_path.read_text(encoding="utf-8") == "USER CONTENT"
        assert skill_path.read_text(encoding="utf-8") == "MY OWN SKILL"
        assert "--force to replace" in out.getvalue()
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            main(["install", "--global", "--target", "claude", "--force"])
        assert "name: vexel" in skill_path.read_text(encoding="utf-8")

    def test_install_refreshes_its_own_stale_files(self, tmp_path, monkeypatch):
        from vexel_cli import templates
        from vexel_cli.cli import main
        import io

        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        claude = tmp_path / ".claude" / "skills" / "vexel" / "SKILL.md"
        cursor = tmp_path / ".cursor" / "skills" / "vexel" / "SKILL.md"
        rule = tmp_path / ".cursor" / "rules" / "vexel.mdc"
        for path, old in ((claude, templates.LEGACY_CLAUDE_SKILLS[0]), (cursor, templates.LEGACY_CURSOR_SKILLS[0]),
                          (rule, templates.LEGACY_CURSOR_RULES[0])):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(old.replace("\n", "\r\n").encode("utf-8"))  # Windows line endings too
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            main(["install", "--global", "--target", "all"])
        assert claude.read_text(encoding="utf-8") == templates.CLAUDE_SKILL
        assert cursor.read_text(encoding="utf-8") == templates.CURSOR_SKILL
        assert not rule.exists() and "always-on rule" in out.getvalue()
        assert out.getvalue().count("updated") == 2

        # A file this version wrote (it carries the marker) is refreshed by the next version.
        claude.write_text(templates.CLAUDE_SKILL.replace("Commands", "Old commands"), encoding="utf-8")
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            main(["install", "--global", "--target", "claude"])
        assert claude.read_text(encoding="utf-8") == templates.CLAUDE_SKILL
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            main(["install", "--global", "--target", "claude"])
        assert "up to date" in out.getvalue()

    def test_skill_templates_are_current(self):
        from vexel_cli import templates

        for skill in (templates.CLAUDE_SKILL, templates.CURSOR_SKILL):
            assert skill.startswith("---\nname: vexel\ndescription: ")
            description = skill.split("description: ", 1)[1].split("\n", 1)[0]
            assert "noisy" in description and "Not for" in description
            assert "hook-post-tool" not in skill
            assert templates.GENERATED_MARKER in skill
        assert not hasattr(templates, "CURSOR_RULE")
        assert "127.0.0.1" not in templates.CURSOR_SKILL  # Cursor's backend cannot reach a local proxy

    def test_install_removes_legacy_hooks_and_keeps_user_hooks(self, tmp_path, monkeypatch):
        from vexel_cli.cli import main
        import io

        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        legacy = "vexel hook-post-tool"
        hooks_path = tmp_path / ".cursor" / "hooks.json"
        hooks_path.parent.mkdir(parents=True)
        hooks_path.write_text(json.dumps({"hooks": [
            {"event": "other", "command": "echo hi"},
            {"event": "postToolUse", "command": legacy, "description": "Vexel prunes bulky tool output"},
        ]}), encoding="utf-8")
        settings_path = tmp_path / ".claude" / "settings.json"
        settings_path.parent.mkdir(parents=True)
        settings_path.write_text(json.dumps({"model": "opus", "hooks": {"PostToolUse": [
            {"matcher": "Bash|Read|Grep", "hooks": [{"type": "command", "command": legacy}]},
            {"matcher": "Edit", "hooks": [{"type": "command", "command": "ruff format"}]},
        ]}}), encoding="utf-8")
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            main(["install", "--global", "--target", "all"])
        assert "Removed 2" in out.getvalue()
        assert json.loads(hooks_path.read_text(encoding="utf-8")) == {
            "hooks": [{"event": "other", "command": "echo hi"}]}
        assert json.loads(settings_path.read_text(encoding="utf-8")) == {"model": "opus", "hooks": {"PostToolUse": [
            {"matcher": "Edit", "hooks": [{"type": "command", "command": "ruff format"}]}]}}

    def test_install_drops_hooks_key_left_empty(self, tmp_path, monkeypatch):
        from vexel_cli.cli import main
        import io

        monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
        settings_path = tmp_path / ".claude" / "settings.json"
        settings_path.parent.mkdir(parents=True)
        settings_path.write_text(json.dumps({"hooks": {"PostToolUse": [
            {"matcher": "Bash|Read|Grep", "hooks": [{"type": "command", "command": "vexel hook-post-tool"}]}]}}),
            encoding="utf-8")
        with mock.patch("sys.stdout", new_callable=io.StringIO):
            main(["install", "--global", "--target", "claude"])
        assert json.loads(settings_path.read_text(encoding="utf-8")) == {}

    def test_stats_empty(self, tmp_path):
        from vexel_cli.cli import main
        import io

        with mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
             mock.patch("vexel_cli.cli.STATS_PATH", tmp_path / "stats.json"):
            main(["stats"])
        assert "0 tokens" in out.getvalue()

    def test_stats_after_prune(self, tmp_path):
        from vexel_cli.cli import main
        import io

        stats_file = tmp_path / "stats.json"
        text = "dup\n" * 50
        with mock.patch("sys.stdin", io.StringIO(text)), \
             mock.patch("sys.stdout", new_callable=io.StringIO), \
             mock.patch("vexel_cli.cli.STATS_PATH", stats_file):
            main(["prune"])
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
             mock.patch("vexel_cli.cli.STATS_PATH", stats_file):
            main(["stats"])
        assert "Runs:         1" in out.getvalue()


# ── wrap command ─────────────────────────────────────────────────────────

class TestWrap:
    def test_wrap_preserves_exit_code(self, tmp_path):
        from vexel_cli.cli import main
        import io

        with mock.patch("sys.stdout", new_callable=io.StringIO), \
             mock.patch("sys.stderr", new_callable=io.StringIO), \
             mock.patch("vexel_cli.cli.STATS_PATH", tmp_path / "stats.json"):
            with pytest.raises(SystemExit) as exc:
                main(["wrap", "--", sys.executable, "-c", "import sys; sys.exit(42)"])
            assert exc.value.code == 42

    def test_wrap_prunes_noisy_output(self, tmp_path):
        from vexel_cli.cli import main
        import io

        script = "print('err\\n' * 100)"
        with mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
             mock.patch("sys.stderr", new_callable=io.StringIO), \
             mock.patch("vexel_cli.cli.STATS_PATH", tmp_path / "stats.json"):
            with pytest.raises(SystemExit) as exc:
                main(["wrap", "--", sys.executable, "-c", script])
            assert exc.value.code == 0
        assert out.getvalue().count("err") >= 1
