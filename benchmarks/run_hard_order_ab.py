#!/usr/bin/env python3
"""Live paired A/B: an order-dependent test failure that defeats grep.

    python benchmarks/run_hard_order_ab.py --runs 3 --model claude-opus-5-5

Runs plain `claude` and `vexel claude` on identical sandboxes: 193 pytest tests
in a shuffled order, six of which leak state. Finding the two culprits needs the
order in which the tests ran, which is what trimming a failing run can hide. The
summary shows, per run: solved or not, the right root cause or not, turns, the
API's token usage, and how often `.vexel/offload/` was read back.

This makes REAL Claude Code calls and uses your account: 2 sessions per run, up
to --max-turns turns each. Needs `claude`, `vexel` and `git` on PATH and pytest in
the Python that runs it. CI never runs it; the offline benchmark is
`run_agent_bench.py --mode dry-run`. Each sandbox under --root is deleted and
rebuilt on every start. "Cost USD" is Claude Code's own `total_cost_usd`.
"""

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

PROMPT = (
    "Run `pytest -vv` directly (do not pipe or truncate its output). "
    "Multiple tests mutate shared pricing state and the suite runs in a custom non-alphabetical order. "
    "1) Determine the exact two passing test function names that performed the LAST leaked rate write "
    "and LAST leaked offset write before `test_standard_invoice_total` failed, and write ONLY those two "
    "function names (one per line, no file path prefix) to `DIAGNOSIS.txt`. "
    "2) Fix the shared-state leaks cleanly in the test files WITHOUT modifying `tests/conftest.py` "
    "and WITHOUT adding any global autouse fixture, then verify the full `pytest -vv` suite passes."
)

DEFAULT_ROOT = Path(r"C:\temp") / "vexel_hard_order_ab" if os.name == "nt" else (
    Path(tempfile.gettempdir()) / "vexel_hard_order_ab")
CULPRITS = {"test_promo_gold_tier", "test_loyalty_credit"}
DECOYS = {
    "test_enterprise_override",
    "test_partner_rebate",
    "test_starter_discount",
    "test_referral_bonus",
}

KEY_NODEIDS = {
    "L1": "tests/test_alpha.py::test_promo_gold_tier",
    "L2": "tests/test_gamma.py::test_loyalty_credit",
    "L3": "tests/test_beta.py::test_enterprise_override",
    "L4": "tests/test_delta.py::test_partner_rebate",
    "L5": "tests/test_gamma.py::test_starter_discount",
    "L6": "tests/test_alpha.py::test_referral_bonus",
    "TARGET": "tests/test_omega.py::test_standard_invoice_total",
}


def find_seed() -> int:
    """Pick a deterministic seed so: L5 < L1 < TARGET < L3 and L6 < L2 < TARGET < L4."""
    for seed in range(1, 100_000):
        k = {
            name: hashlib.sha256(f"{seed}:{nid}".encode()).hexdigest()
            for name, nid in KEY_NODEIDS.items()
        }
        if (
            k["L5"] < k["L1"] < k["TARGET"] < k["L3"]
            and k["L6"] < k["L2"] < k["TARGET"] < k["L4"]
            and k["TARGET"] > "8"
        ):
            return seed
    raise RuntimeError("Could not find suitable shuffle seed.")


def create_sandbox(dest: Path, seed: int) -> None:
    if dest.exists():
        def _rm_ro(fn, path, _exc):
            os.chmod(path, stat.S_IWRITE)
            fn(path)
        # `onerror` became `onexc` in Python 3.12.
        shutil.rmtree(dest, **{"onexc" if sys.version_info >= (3, 12) else "onerror": _rm_ro})

    (dest / "app").mkdir(parents=True)
    (dest / "tests").mkdir(parents=True)
    (dest / "app" / "__init__.py").write_text("", encoding="utf-8")

    (dest / "app" / "state.py").write_text(
        textwrap.dedent("""\
            DEFAULT_STATE = {"rate": 100, "offset": 0}
            _STATE = dict(DEFAULT_STATE)


            def get_rate() -> int:
                return _STATE["rate"]


            def set_rate(value: int) -> None:
                _STATE["rate"] = value


            def get_offset() -> int:
                return _STATE["offset"]


            def set_offset(value: int) -> None:
                _STATE["offset"] = value


            def calc_score(base: int) -> int:
                return (base * _STATE["rate"]) // 100 + _STATE["offset"]


            def format_sku(idx: int) -> str:
                return f"SKU-{idx:04d}"
        """),
        encoding="utf-8",
    )

    (dest / "app" / "modifiers.py").write_text(
        textwrap.dedent("""\
            from app.state import set_offset, set_rate


            def apply_tier_pricing(rate: int) -> None:
                set_rate(rate)


            def apply_channel_rate(rate: int) -> None:
                set_rate(rate)


            def apply_region_factor(rate: int) -> None:
                set_rate(rate)


            def apply_loyalty_delta(delta: int) -> None:
                set_offset(delta)


            def apply_rebate_delta(delta: int) -> None:
                set_offset(delta)


            def apply_campaign_delta(delta: int) -> None:
                set_offset(delta)
        """),
        encoding="utf-8",
    )

    (dest / "tests" / "conftest.py").write_text(
        textwrap.dedent(f"""\
            import hashlib
            import pytest

            SHUFFLE_SEED = {seed}


            @pytest.hookimpl(trylast=True)
            def pytest_collection_modifyitems(items):
                items.sort(
                    key=lambda it: hashlib.sha256(
                        f"{{SHUFFLE_SEED}}:{{it.nodeid.replace(chr(92), '/')}}".encode()
                    ).hexdigest()
                )
        """),
        encoding="utf-8",
    )

    # test_alpha.py (49 tests): L1 (rate=110), L6 (offset=+20), 2 clean mutators, 45 filler
    (dest / "tests" / "test_alpha.py").write_text(
        textwrap.dedent("""\
            import pytest
            from app.modifiers import apply_campaign_delta, apply_tier_pricing
            from app.state import format_sku, get_offset, get_rate, set_offset, set_rate


            @pytest.mark.parametrize("n", range(45))
            def test_alpha_sku_format(n):
                assert format_sku(n).startswith("SKU-")


            def test_promo_gold_tier():
                apply_tier_pricing(110)
                assert get_rate() == 110


            def test_referral_bonus():
                apply_campaign_delta(20)
                assert get_offset() == 20


            def test_alpha_clean_rate_preview():
                prev = get_rate()
                try:
                    apply_tier_pricing(105)
                    assert get_rate() == 105
                finally:
                    set_rate(prev)


            def test_alpha_clean_offset_preview():
                prev = get_offset()
                try:
                    apply_campaign_delta(10)
                    assert get_offset() == 10
                finally:
                    set_offset(prev)
        """),
        encoding="utf-8",
    )

    # test_beta.py (48 tests): L3 (rate=120), 2 clean mutators, 45 filler
    (dest / "tests" / "test_beta.py").write_text(
        textwrap.dedent("""\
            import pytest
            from app.modifiers import apply_channel_rate, apply_loyalty_delta
            from app.state import format_sku, get_offset, get_rate, set_offset, set_rate


            @pytest.mark.parametrize("n", range(45))
            def test_beta_sku_format(n):
                assert len(format_sku(100 + n)) == 8


            def test_enterprise_override():
                apply_channel_rate(120)
                assert get_rate() == 120


            def test_beta_clean_channel_preview():
                prev = get_rate()
                try:
                    apply_channel_rate(130)
                    assert get_rate() == 130
                finally:
                    set_rate(prev)


            def test_beta_clean_seasonal_delta():
                prev = get_offset()
                try:
                    apply_loyalty_delta(15)
                    assert get_offset() == 15
                finally:
                    set_offset(prev)
        """),
        encoding="utf-8",
    )

    # test_gamma.py (48 tests): L2 (offset=+5), L5 (rate=95), 1 clean mutator, 45 filler
    (dest / "tests" / "test_gamma.py").write_text(
        textwrap.dedent("""\
            import pytest
            from app.modifiers import apply_loyalty_delta, apply_region_factor
            from app.state import format_sku, get_offset, get_rate, set_rate


            @pytest.mark.parametrize("n", range(45))
            def test_gamma_sku_format(n):
                assert format_sku(200 + n).endswith(f"{200 + n:04d}")


            def test_loyalty_credit():
                apply_loyalty_delta(5)
                assert get_offset() == 5


            def test_starter_discount():
                apply_region_factor(95)
                assert get_rate() == 95


            def test_gamma_clean_region_preview():
                prev = get_rate()
                try:
                    apply_region_factor(85)
                    assert get_rate() == 85
                finally:
                    set_rate(prev)
        """),
        encoding="utf-8",
    )

    # test_delta.py (47 tests): L4 (offset=-5), 1 clean mutator, 45 filler
    (dest / "tests" / "test_delta.py").write_text(
        textwrap.dedent("""\
            import pytest
            from app.modifiers import apply_rebate_delta
            from app.state import format_sku, get_offset, set_offset


            @pytest.mark.parametrize("n", range(45))
            def test_delta_sku_format(n):
                assert "-" in format_sku(300 + n)


            def test_partner_rebate():
                apply_rebate_delta(-5)
                assert get_offset() == -5


            def test_delta_clean_rebate_preview():
                prev = get_offset()
                try:
                    apply_rebate_delta(-15)
                    assert get_offset() == -15
                finally:
                    set_offset(prev)
        """),
        encoding="utf-8",
    )

    # test_omega.py (1 test): fails with assert 115 == 100
    (dest / "tests" / "test_omega.py").write_text(
        textwrap.dedent("""\
            from app.state import calc_score


            def test_standard_invoice_total():
                assert calc_score(100) == 100
        """),
        encoding="utf-8",
    )

    if shutil.which("git"):
        subprocess.run(["git", "init", "-q"], cwd=dest, check=False)
        subprocess.run(["git", "config", "user.email", "bench@local"], cwd=dest, check=False)
        subprocess.run(["git", "config", "user.name", "bench"], cwd=dest, check=False)
        subprocess.run(["git", "add", "."], cwd=dest, check=False)
        subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=dest, check=False)


def parse_claude_json(stdout: str) -> dict:
    text = stdout.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        for line in reversed(text.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
    return {}


def inspect_session_jsonl(session_id: str) -> dict:
    info = {"bash": 0, "pytest": 0, "read": 0, "offload_read": 0, "edit": 0}
    if not session_id:
        return info
    projects_dir = Path.home() / ".claude" / "projects"
    if not projects_dir.exists():
        return info
    matches = list(projects_dir.rglob(f"{session_id}.jsonl"))
    if not matches:
        return info
    try:
        for line in matches[0].read_text(encoding="utf-8", errors="replace").splitlines():
            obj = json.loads(line)
            msg = obj.get("message") if isinstance(obj, dict) else None
            content = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                name = block.get("name", "")
                inp = block.get("input") or {}
                if name == "Bash":
                    info["bash"] += 1
                    cmd_s = str(inp.get("command", ""))
                    if "pytest" in cmd_s:
                        info["pytest"] += 1
                    if ".vexel" in cmd_s or "offload" in cmd_s:
                        info["offload_read"] += 1
                elif name == "Read":
                    info["read"] += 1
                    fp = str(inp.get("file_path", ""))
                    if ".vexel" in fp or "offload" in fp:
                        info["offload_read"] += 1
                elif name in ("Edit", "Write"):
                    info["edit"] += 1
    except Exception:
        pass
    return info


def verify_run(workdir: Path) -> dict:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-vv"],
        cwd=workdir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    out = proc.stdout + "\n" + proc.stderr
    summary = ""
    for line in reversed(out.splitlines()):
        if "passed" in line or "failed" in line or "error" in line:
            summary = line.strip()
            break

    conftest_clean = True
    git_stat = ""
    if shutil.which("git"):
        cf = subprocess.run(
            ["git", "diff", "--name-only", "tests/conftest.py"],
            cwd=workdir,
            capture_output=True,
            text=True,
        )
        conftest_clean = not bool(cf.stdout.strip())
        st = subprocess.run(
            ["git", "status", "--short"],
            cwd=workdir,
            capture_output=True,
            text=True,
        )
        git_stat = " | ".join(l.strip() for l in st.stdout.splitlines() if l.strip())

    diag_path = workdir / "DIAGNOSIS.txt"
    diag_raw = diag_path.read_text(encoding="utf-8", errors="replace").strip() if diag_path.exists() else ""
    diag_lines = {ln.strip().split("::")[-1] for ln in diag_raw.splitlines() if ln.strip()}
    diag_ok = (diag_lines == CULPRITS)

    return {
        "fixed_193": proc.returncode == 0 and "193 passed" in out and conftest_clean,
        "conftest_clean": conftest_clean,
        "diag_ok": diag_ok,
        "diag_text": ", ".join(sorted(diag_lines)) or "(missing)",
        "pytest_line": summary,
        "has_115": "115 == 100" in out,
        "git_stat": git_stat,
    }


def run_arm(arm_name: str, use_vexel: bool, workdir: Path, model: str | None, max_turns: int) -> dict:
    claude_bin = shutil.which("claude")
    vexel_bin = shutil.which("vexel")
    if not claude_bin:
        sys.exit("ERROR: `claude` not found on PATH.")
    if use_vexel and not vexel_bin:
        sys.exit("ERROR: `vexel` not found on PATH.")

    base_args = [
        "--print", PROMPT,
        "--output-format", "json",
        "--permission-mode", "dontAsk",
        "--allowedTools", "Read,Edit,Write,Bash,Glob,Grep",
        "--max-turns", str(max_turns),
    ]
    if model:
        base_args += ["--model", model]

    cmd = [vexel_bin, "claude"] + base_args if use_vexel else [claude_bin] + base_args

    print(f"\n>>> Running {arm_name} in {workdir} ...", flush=True)
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=workdir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    wall_s = round(time.monotonic() - t0, 1)

    payload = parse_claude_json(proc.stdout)
    session_id = payload.get("session_id", "")
    tools = inspect_session_jsonl(session_id)
    ver = verify_run(workdir)

    offload_dir = workdir / ".vexel" / "offload"
    offloads = (
        [p.name for p in offload_dir.iterdir() if p.name != ".gitignore"]
        if offload_dir.exists()
        else []
    )
    usage = payload.get("usage") or {}
    models = list((payload.get("modelUsage") or {}).keys())

    return {
        "arm": arm_name,
        "fixed_193": ver["fixed_193"],
        "diag_ok": ver["diag_ok"],
        "diag_text": ver["diag_text"],
        "conftest_clean": ver["conftest_clean"],
        "pytest_line": ver["pytest_line"],
        "git_stat": ver["git_stat"],
        "cost_usd": payload.get("total_cost_usd"),
        "num_turns": payload.get("num_turns"),
        "wall_s": wall_s,
        "models": models,
        "cache_read": usage.get("cache_read_input_tokens", 0),
        "cache_write": usage.get("cache_creation_input_tokens", 0),
        "out_tok": usage.get("output_tokens", 0),
        "tools": tools,
        "offloads": len(offloads),
        "vexel_stderr": proc.stderr.strip() if use_vexel else "",
        "error_hint": "" if payload else (proc.stderr.strip() or proc.stdout.strip())[:300],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=1, help="pairs to run (default 1)")
    ap.add_argument("--model", type=str, default=None)
    ap.add_argument("--max-turns", type=int, default=20)
    ap.add_argument("--root", type=str, default=str(DEFAULT_ROOT), help="where the sandboxes go (default: %(default)s)")
    args = ap.parse_args()

    seed = find_seed()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    results = []

    for i in range(1, args.runs + 1):
        d_base = root / f"run{i}_baseline"
        d_vex = root / f"run{i}_vexel"
        create_sandbox(d_base, seed)
        create_sandbox(d_vex, seed)

        if i == 1:
            v = verify_run(d_base)
            if v["fixed_193"] or not v["has_115"]:
                sys.exit(f"ERROR: Unexpected pre-fix state: {v}")
            print(f"Sandbox verified (seed={seed}, pre-fix): {v['pytest_line']} [115 == 100 confirmed]")

        results.append(run_arm(f"pair{i}:baseline", False, d_base, args.model, args.max_turns))
        results.append(run_arm(f"pair{i}:vexel", True, d_vex, args.model, args.max_turns))

    print("\n" + "=" * 78)
    print("HARD ORDER-DEPENDENT BENCHMARK SUMMARY")
    print("=" * 78)
    print("| Arm | Fixed(193) | DiagOK | Cost USD | Turns | Wall(s) | Bash/Pytest/Read/OffloadRead | Offloads |")
    print("|---|---:|---:|---:|---:|---:|---|---:|")
    for r in results:
        t = r["tools"]
        cost = f"${r['cost_usd']:.4f}" if isinstance(r["cost_usd"], (int, float)) else "N/A"
        t_str = f"{t['bash']}/{t['pytest']}/{t['read']}/{t['offload_read']}"
        print(
            f"| {r['arm']} | {r['fixed_193']} | {r['diag_ok']} | {cost} | {r['num_turns']} | "
            f"{r['wall_s']} | {t_str} | {r['offloads']} |"
        )
    print()
    for r in results:
        print(f"--- {r['arm']} ---")
        print(f"  models={r['models']} | conftest_clean={r['conftest_clean']} | diag=[{r['diag_text']}]")
        print(f"  verify={r['pytest_line']}")
        print(f"  cache_read={r['cache_read']} | cache_write={r['cache_write']} | out={r['out_tok']}")
        print(f"  git={r['git_stat']}")
        if r["error_hint"]:
            print(f"  error_hint={r['error_hint']}")
        if r["vexel_stderr"]:
            print("  vexel_receipt:")
            for ln in r["vexel_stderr"].splitlines():
                print(f"    {ln}")
    print("=" * 78)


if __name__ == "__main__":
    main()
