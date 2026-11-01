"""Orchestrate PM OFF / PM ON validation runs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from build_memora_context_management_system.backend.eval.product_validation.checkpoint import (
    CheckpointError,
    assert_resume_config,
    format_progress,
    load_checkpoint,
)
from build_memora_context_management_system.backend.eval.product_validation.grading import (
    grade_recovery_turns,
)
from build_memora_context_management_system.backend.eval.product_validation.http_client import (
    MemoraHttpClient,
)
from build_memora_context_management_system.backend.eval.product_validation.report import (
    comparison_table,
    interpretation_block,
)
from build_memora_context_management_system.backend.eval.product_validation.replay import (
    ConversationRun,
    RunConfig,
    _run_from_checkpoint,
    replay_conversation,
)
from build_memora_context_management_system.backend.eval.product_validation.scenario import (
    SCENARIO_ID,
    USER_TURNS,
)

DEFAULT_PORT = int(os.environ.get("MEMORA_PV_PORT", "8765"))
DEFAULT_MODEL = os.environ.get("MEMORA_PV_MAIN_MODEL", "gpt-oss:20b")
# Prompt size the main model must read untruncated; 0 skips the preflight.
MIN_CONTEXT_TOKENS = int(os.environ.get("MEMORA_PV_MIN_CONTEXT_TOKENS", "16000"))
OUTPUT_DIR = Path(
    os.environ.get(
        "MEMORA_PV_OUTPUT_DIR",
        os.path.join(os.environ.get("TEMP", "."), "memora_product_validation"),
    )
)


@dataclass
class ValidationReport:
    scenario_id: str
    off: dict[str, Any]
    on: dict[str, Any]
    comparison: dict[str, Any]
    recovery_off: dict[str, Any]
    recovery_on: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "run_a_pm_off": self.off,
            "run_b_pm_on": self.on,
            "comparison": self.comparison,
            "recovery_off": self.recovery_off,
            "recovery_on": self.recovery_on,
        }


class _HttpTransport:
    def __init__(self, client: MemoraHttpClient, run_config: RunConfig):
        self._client = client
        self._cfg = run_config

    def create_session(self, label: str) -> tuple[str, str]:
        return self._client.create_session(label)

    def chat(
        self,
        session_id: str,
        session_token: str,
        items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return self._client.chat(
            session_id,
            session_token,
            items,
            comparison_enabled=self._cfg.comparison_enabled,
            optimize=self._cfg.optimize,
            use_analyzer=self._cfg.use_analyzer,
            provider=self._cfg.provider,
            main_model=self._cfg.main_model,
        )

    def session_alive(self, session_id: str, session_token: str) -> bool:
        return self._client.session_alive(session_id, session_token)


def ollama_model_available(model: str, base: str = "http://127.0.0.1:11434") -> bool:
    try:
        import urllib.request

        with urllib.request.urlopen(f"{base.rstrip('/')}/api/tags", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        want = model.split(":")[0]
        for m in data.get("models", []):
            name = (m.get("name") or "").split(":")[0]
            if name == want or (m.get("name") or "") == model:
                return True
        return False
    except OSError:
        return False


def ollama_prompt_tokens_read(
    model: str, probe_tokens: int, base: str = "http://127.0.0.1:11434"
) -> int:
    """Prompt tokens Ollama actually reads for a ~probe_tokens prompt on the
    OpenAI-compatible endpoint Memora uses (no per-request num_ctx there)."""
    import urllib.request

    body = {
        "model": model,
        "messages": [{"role": "user", "content": "word " * probe_tokens}],
        "max_tokens": 1,
        "temperature": 0,
    }
    req = urllib.request.Request(
        f"{base.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return int((data.get("usage") or {}).get("prompt_tokens") or 0)


def require_untruncated_context(model: str, probe_tokens: int = MIN_CONTEXT_TOKENS) -> None:
    if probe_tokens <= 0:
        return
    read = ollama_prompt_tokens_read(model, probe_tokens)
    if read < 0.9 * probe_tokens:
        raise RuntimeError(
            f"Ollama read only {read} of ~{probe_tokens} prompt tokens: its context "
            "window truncates Memora's prompt. Restart Ollama with "
            "OLLAMA_CONTEXT_LENGTH=32768 (or larger) before validation, or set "
            "MEMORA_PV_MIN_CONTEXT_TOKENS=0 to skip this check."
        )
    print(f"Ollama context check: read {read} of ~{probe_tokens} prompt tokens")


def _server_env(pm_enabled: bool, port: int) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("SUPABASE_URL", "")
    env.setdefault("SUPABASE_SECRET_KEY", "")
    env["MAIN_LLM_PROVIDER"] = "ollama"
    env["MAIN_LLM_MODEL"] = DEFAULT_MODEL
    env["OLLAMA_LLM_MODEL"] = DEFAULT_MODEL
    env["PROGRESS_MEMORY_ENABLED"] = "true" if pm_enabled else "false"
    if pm_enabled:
        env.setdefault("PROGRESS_MEMORY_COMPACTION", "true")
        env.setdefault("PROGRESS_MEMORY_MAINTAIN_RATIO", "0")
    env.setdefault("MEMORA_RATE_LIMIT_CHAT", "10000/60")
    env.setdefault("MEMORA_RATE_LIMIT_SESSIONS", "10000/60")
    env.setdefault("MEMORA_RATE_LIMIT_READ", "10000/60")
    # Eval-only: long local prompts on a partly CPU-offloaded gpt-oss exceed the
    # 45 s product default; 120 s is the configured maximum.
    env.setdefault("MEMORA_TIMEOUT_MS", "120000")
    return env


def _log_tail(log_path: Path | None, limit: int = 4000) -> str:
    if log_path is None or not log_path.exists():
        return ""
    return log_path.read_bytes()[-limit:].decode("utf-8", errors="replace")


def start_api_server(
    pm_enabled: bool, port: int, log_path: Path | None = None
) -> subprocess.Popen:
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "build_memora_context_management_system.backend.api:api",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-server-header",
    ]
    # Never a PIPE: an undrained pipe blocks the server once its logs fill it.
    if log_path is None:
        return subprocess.Popen(
            cmd,
            env=_server_env(pm_enabled, port),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log:
        return subprocess.Popen(
            cmd,
            env=_server_env(pm_enabled, port),
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def wait_for_health(
    client: MemoraHttpClient,
    proc: subprocess.Popen,
    timeout_s: float = 90,
    log_path: Path | None = None,
) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"API server exited early:\n{_log_tail(log_path)}")
        if client.health_ok():
            return
        time.sleep(0.4)
    raise TimeoutError("Memora API did not become healthy in time")


def run_config(pm_enabled: bool) -> RunConfig:
    return RunConfig(
        progress_memory_enabled=pm_enabled,
        comparison_enabled=os.environ.get("MEMORA_PV_COMPARISON", "").lower()
        in ("1", "true", "yes"),
        main_model=DEFAULT_MODEL,
    )


def run_arm(
    transport_factory: Callable[[RunConfig], Any],
    pm_enabled: bool,
    *,
    on_turn: Callable[[int, int], None] | None = None,
    checkpoint_path: Path | None = None,
    checkpoint: dict[str, Any] | None = None,
    validation_run_id: str | None = None,
) -> ConversationRun:
    cfg = run_config(pm_enabled)
    if checkpoint is not None:
        assert_resume_config(checkpoint, provider=cfg.provider, main_model=cfg.main_model)
    transport = transport_factory(cfg)
    return replay_conversation(
        transport,
        USER_TURNS,
        cfg,
        on_turn=on_turn,
        checkpoint=checkpoint,
        checkpoint_path=checkpoint_path,
        validation_run_id=validation_run_id,
    )


def build_report(off_run: ConversationRun, on_run: ConversationRun) -> ValidationReport:
    off_tot = off_run.totals()
    on_tot = on_run.totals()
    recovery_off = grade_recovery_turns(off_run.recovery_answers, off_run.turns)
    recovery_on = grade_recovery_turns(on_run.recovery_answers, on_run.turns)
    comparison = {
        "main_input_tokens": {"off": off_tot.main_input_tokens, "on": on_tot.main_input_tokens},
        "main_output_tokens": {"off": off_tot.main_output_tokens, "on": on_tot.main_output_tokens},
        "optimizer_context_saved": {
            "off": off_tot.main_context_input_saved,
            "on": on_tot.main_context_input_saved,
        },
        "avg_input_reduction_pct": {
            "off": off_tot.avg_input_reduction_pct,
            "on": on_tot.avg_input_reduction_pct,
        },
        "pm_analyzer_tokens": {"off": off_tot.pm_analyzer_tokens, "on": on_tot.pm_analyzer_tokens},
        "pm_injections": {"off": off_tot.pm_injections, "on": on_tot.pm_injections},
        "recovery_score": {"off": recovery_off["score"], "on": recovery_on["score"]},
        "turn_outcomes": {"off": off_tot.outcomes, "on": on_tot.outcomes},
        "truncated_turns": {"off": off_tot.truncated_turns, "on": on_tot.truncated_turns},
        "system_total_tokens": {
            "off": off_tot.system_total_tokens,
            "on": on_tot.system_total_tokens,
        },
        "main_input_reduction_vs_off_pct": (
            None
            if not off_tot.main_input_tokens
            else (
                (off_tot.main_input_tokens - on_tot.main_input_tokens)
                / off_tot.main_input_tokens
                * 100
            )
        ),
    }
    return ValidationReport(
        scenario_id=SCENARIO_ID,
        off=off_run.to_dict(),
        on=on_run.to_dict(),
        comparison=comparison,
        recovery_off=recovery_off,
        recovery_on=recovery_on,
    )


def print_report(report: ValidationReport) -> None:
    off_tot = aggregate_from_dict(report.off)
    on_tot = aggregate_from_dict(report.on)
    print(comparison_table(off_tot, on_tot))
    print(
        interpretation_block(
            report.recovery_off,
            report.recovery_on,
            off_tot,
            on_tot,
        )
    )
    print("")
    print(f"Turn outcomes PM OFF: {off_tot.outcomes}")
    print(f"Turn outcomes PM ON:  {on_tot.outcomes}")
    for label, recovery in (("OFF", report.recovery_off), ("ON: ", report.recovery_on)):
        print(f"Recovery PM {label}: {recovery['score']}")
        for q in recovery["questions"]:
            verdict = "PASS" if q["passed"] else f"FAIL [{q.get('failure_cause')}]"
            truncated = " (prompt truncated)" if q.get("prompt_truncated") else ""
            print(f"  {q['question_id']}: {verdict} {q.get('missing')}{truncated}")


def aggregate_from_dict(run: dict[str, Any]):
    from build_memora_context_management_system.backend.eval.product_validation.telemetry import (
        RunTotals,
        TurnTelemetry,
        aggregate_turns,
    )

    rows = [TurnTelemetry(**t) for t in run.get("turns", [])]
    return aggregate_turns(rows)


def save_report(report: ValidationReport, directory: Path | None = None) -> Path:
    out_dir = directory or OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{SCENARIO_ID}_report.json"
    path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return path


def print_checkpoint_status(path: Path) -> None:
    if path.is_dir():
        files = sorted(path.glob("pm_*.json"))
        if not files:
            raise CheckpointError(f"no arm checkpoints in {path}")
        for item in files:
            print(format_progress(load_checkpoint(item)))
            print(f"file: {item}")
            print("")
        return
    print(format_progress(load_checkpoint(path)))
    print(f"file: {path}")


def _maybe_final_report(directory: Path) -> ValidationReport | None:
    off_path = directory / "pm_off.json"
    on_path = directory / "pm_on.json"
    if not off_path.exists() or not on_path.exists():
        return None
    off_cp = load_checkpoint(off_path)
    on_cp = load_checkpoint(on_path)
    if off_cp["completed_turn"] < off_cp["planned_turns"]:
        return None
    if on_cp["completed_turn"] < on_cp["planned_turns"]:
        return None
    if off_cp["validation_run_id"] != on_cp["validation_run_id"]:
        raise CheckpointError("PM OFF and PM ON checkpoints belong to different validation runs")
    report = build_report(
        _run_from_checkpoint(run_config(False), off_cp),
        _run_from_checkpoint(run_config(True), on_cp),
    )
    path = save_report(report, directory)
    print(f"\nSaved: {path}")
    print_report(report)
    return report


def run_live_validation(
    *,
    port: int = DEFAULT_PORT,
    spawn_server: bool = True,
    base_url: str | None = None,
    resume: Path | None = None,
    status_only: bool = False,
) -> ValidationReport | None:
    if status_only:
        if resume is None:
            raise CheckpointError("--status requires a checkpoint file or run directory")
        print_checkpoint_status(resume)
        return None
    if not ollama_model_available(DEFAULT_MODEL):
        raise RuntimeError(
            f"Ollama model {DEFAULT_MODEL!r} not found at http://127.0.0.1:11434 — "
            "pull/start Ollama before validation."
        )
    require_untruncated_context(DEFAULT_MODEL)

    if resume is None:
        run_id = uuid.uuid4().hex
        directory = OUTPUT_DIR / run_id
        arms: list[tuple[bool, Path, dict | None]] = [
            (False, directory / "pm_off.json", None),
            (True, directory / "pm_on.json", None),
        ]
    else:
        target = resume if resume.is_file() else None
        directory = resume if resume.is_dir() else resume.parent
        if target is None:
            arms = []
            for enabled, name in ((False, "pm_off.json"), (True, "pm_on.json")):
                path = directory / name
                if not path.exists():
                    arms.append((enabled, path, None))
                    continue
                loaded = load_checkpoint(path)
                if loaded["completed_turn"] >= loaded["planned_turns"]:
                    print(format_progress(loaded))
                    continue
                arms.append((enabled, path, loaded))
        else:
            loaded = load_checkpoint(target)
            if loaded["completed_turn"] >= loaded["planned_turns"]:
                print(format_progress(loaded))
                return _maybe_final_report(directory)
            arms = [(bool(loaded["progress_memory_enabled"]), target, loaded)]
        if not arms:
            return _maybe_final_report(directory)
        existing_ids = [
            row["validation_run_id"] for _, _, row in arms if row is not None
        ]
        if not existing_ids:
            found = list(directory.glob("pm_*.json"))
            existing_ids = [load_checkpoint(found[0])["validation_run_id"]] if found else []
        if len(set(existing_ids)) > 1:
            raise CheckpointError("checkpoints in this directory use different validation_run_id values")
        run_id = existing_ids[0] if existing_ids else uuid.uuid4().hex

    def run_with_spawn(pm: bool, checkpoint_path: Path, existing: dict | None) -> ConversationRun:
        proc = None
        url = base_url or f"http://127.0.0.1:{port}"
        client = MemoraHttpClient(url)
        if not spawn_server:
            raise RuntimeError("spawn_server=False requires external orchestration (not implemented)")
        log_path = checkpoint_path.with_suffix(".server.log")
        proc = start_api_server(pm, port, log_path)
        try:
            wait_for_health(client, proc, log_path=log_path)
            print(f"API ready (PM={'on' if pm else 'off'}) at {url}")
            print(f"checkpoint: {checkpoint_path}")

            def factory(cfg: RunConfig):
                return _HttpTransport(client, cfg)

            return run_arm(
                factory,
                pm,
                on_turn=lambda n, total: print(f"  turn {n}/{total}", flush=True),
                checkpoint_path=checkpoint_path,
                checkpoint=existing,
                validation_run_id=run_id,
            )
        finally:
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()

    if resume is None:
        print(f"validation_run_id: {run_id}")
        print(f"checkpoints: {directory}")
    for enabled, path, existing in arms:
        label = "ON" if enabled else "OFF"
        print(f"=== Run PM {label} ===")
        run_with_spawn(enabled, path, existing)
    return _maybe_final_report(directory)
