"""Checkpoint and resume tests for the product-validation harness."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from build_memora_context_management_system.backend.eval.product_validation.checkpoint import (
    CHECKPOINT_SCHEMA,
    CheckpointError,
    atomic_write_json,
    format_progress,
    load_checkpoint,
    new_checkpoint,
    validate_checkpoint,
)
from build_memora_context_management_system.backend.eval.product_validation.harness import (
    _maybe_final_report,
)
from build_memora_context_management_system.backend.eval.product_validation.replay import (
    RunConfig,
    replay_conversation,
)
from build_memora_context_management_system.backend.eval.product_validation.scenario import (
    USER_TURNS,
)


class MockTransport:
    _seq = 0

    def __init__(self, alive=True):
        self.calls = 0
        self.seen_sessions: list[str] = []
        self.alive = alive

    def create_session(self, label: str) -> tuple[str, str]:
        MockTransport._seq += 1
        sid = f"session-{MockTransport._seq}"
        return sid, f"token-{sid}"

    def session_alive(self, session_id: str, session_token: str) -> bool:
        return self.alive

    def chat(self, session_id, session_token, items):
        self.calls += 1
        self.seen_sessions.append(session_id)
        return {
            "answer": f"reply-{items[-1]['id']}",
            "provider_status": "success",
            "usage": {
                "main_input_tokens": 10,
                "main_output_tokens": 2,
                "main_total_tokens": 12,
            },
            "prompt_savings": {
                "input_tokens_original": 20,
                "input_tokens_pruned": 16,
                "input_tokens_saved": 4,
                "input_reduction_pct": 20.0,
            },
        }


def _turns():
    return USER_TURNS[:4]


def test_checkpoint_written_after_each_turn(tmp_path: Path):
    path = tmp_path / "pm_off.json"
    transport = MockTransport()
    replay_conversation(
        transport,
        _turns(),
        RunConfig(False),
        checkpoint_path=path,
        validation_run_id="run-1",
    )
    saved = load_checkpoint(path)
    assert saved["schema_version"] == CHECKPOINT_SCHEMA
    assert saved["completed_turn"] == 4
    assert saved["arm"] == "PM_OFF"
    assert len(saved["turns"]) == 4
    assert saved["turns"][0]["main_input_tokens"] == 10
    assert not path.with_suffix(".json.tmp").exists()


def test_atomic_replace_keeps_previous_file_when_replace_fails(tmp_path: Path, monkeypatch):
    path = tmp_path / "pm_off.json"
    atomic_write_json(path, {"keep": True})
    original = path.read_text(encoding="utf-8")

    def boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.eval.product_validation.checkpoint.os.replace",
        boom,
    )
    with pytest.raises(OSError):
        atomic_write_json(path, {"keep": False})
    assert path.read_text(encoding="utf-8") == original


def test_resume_skips_completed_turns(tmp_path: Path):
    path = tmp_path / "pm_off.json"
    first = MockTransport()
    replay_conversation(
        first,
        _turns(),
        RunConfig(False),
        checkpoint_path=path,
        validation_run_id="run-1",
    )
    saved = load_checkpoint(path)
    saved["completed_turn"] = 2
    saved["turns"] = saved["turns"][:2]
    saved["history"] = saved["history"][:4]
    atomic_write_json(path, saved)

    second = MockTransport()
    resumed = replay_conversation(
        second,
        _turns(),
        RunConfig(False),
        checkpoint=load_checkpoint(path),
        checkpoint_path=path,
        validation_run_id="run-1",
    )
    assert second.calls == 2
    assert [row.turn for row in resumed.turns] == [1, 2, 3, 4]
    assert load_checkpoint(path)["completed_turn"] == 4
    assert resumed.totals().main_input_tokens == 40


def test_pm_arms_stay_isolated(tmp_path: Path):
    off = tmp_path / "pm_off.json"
    on = tmp_path / "pm_on.json"
    replay_conversation(
        MockTransport(),
        _turns()[:1],
        RunConfig(False),
        checkpoint_path=off,
        validation_run_id="run-1",
    )
    replay_conversation(
        MockTransport(),
        _turns()[:1],
        RunConfig(True),
        checkpoint_path=on,
        validation_run_id="run-1",
    )
    off_cp = load_checkpoint(off)
    on_cp = load_checkpoint(on)
    assert off_cp["arm"] == "PM_OFF" and on_cp["arm"] == "PM_ON"
    assert off_cp["session_id"] != on_cp["session_id"]
    assert off_cp["validation_run_id"] == on_cp["validation_run_id"]


def test_corrupt_checkpoint_is_rejected(tmp_path: Path):
    path = tmp_path / "pm_off.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CheckpointError, match="corrupt"):
        load_checkpoint(path)
    assert path.read_text(encoding="utf-8") == "{not json"


def test_incompatible_schema_is_rejected(tmp_path: Path):
    path = tmp_path / "pm_off.json"
    body = new_checkpoint(
        validation_run_id="run-1",
        progress_memory_enabled=False,
        provider="ollama",
        main_model="gpt-oss:20b",
        comparison_enabled=False,
        planned_turns=1,
        session_id="s",
        session_token="t",
    )
    body["schema_version"] = 99
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(CheckpointError, match="incompatible checkpoint schema"):
        load_checkpoint(path)
    assert json.loads(path.read_text(encoding="utf-8"))["schema_version"] == 99


def test_dead_session_rebinds_same_arm_only(tmp_path: Path):
    path = tmp_path / "pm_on.json"
    replay_conversation(
        MockTransport(),
        _turns()[:2],
        RunConfig(True),
        checkpoint_path=path,
        validation_run_id="run-1",
    )
    saved = load_checkpoint(path)
    saved["completed_turn"] = 1
    saved["turns"] = saved["turns"][:1]
    atomic_write_json(path, saved)
    transport = MockTransport(alive=False)
    replay_conversation(
        transport,
        _turns()[:2],
        RunConfig(True),
        checkpoint=load_checkpoint(path),
        checkpoint_path=path,
    )
    resumed = load_checkpoint(path)
    assert resumed["session_replacements"]
    assert resumed["session_replacements"][0]["from_session_id"] != resumed["session_id"]
    assert resumed["arm"] == "PM_ON"
    assert transport.calls == 1


def test_progress_text_and_final_report(tmp_path: Path, capsys):
    off = tmp_path / "pm_off.json"
    on = tmp_path / "pm_on.json"
    for path, enabled in ((off, False), (on, True)):
        replay_conversation(
            MockTransport(),
            _turns()[:1],
            RunConfig(enabled),
            checkpoint_path=path,
            validation_run_id="run-1",
        )
    text = format_progress(load_checkpoint(off))
    assert "PM_OFF" in text and "Turn 1 / 1" in text
    report = _maybe_final_report(tmp_path)
    assert report is not None
    assert report.comparison["main_input_tokens"]["off"] == 10
    assert report.comparison["main_input_tokens"]["on"] == 10
    assert "recovery_score" in report.comparison


def test_previous_scenario_checkpoint_cannot_be_resumed():
    current = new_checkpoint(
        validation_run_id="old-run",
        progress_memory_enabled=False,
        provider="ollama",
        main_model="gpt-oss:20b",
        comparison_enabled=False,
        planned_turns=44,
        session_id="s",
        session_token="t",
    )
    validate_checkpoint(current)
    stale = dict(current)
    stale["scenario_id"] = "pv_backend_migration_v1"
    stale["scenario_version"] = "1"
    with pytest.raises(CheckpointError, match="scenario_id"):
        validate_checkpoint(stale)
    stale_digest = dict(current)
    stale_digest["scenario_digest"] = "0" * 64
    with pytest.raises(CheckpointError, match="scenario_digest"):
        validate_checkpoint(stale_digest)
