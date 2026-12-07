"""The stateless web API must never offload (write payloads to disk).

Local reversible offloading is a CLI-only feature (`vexel prune` / `vexel proxy`
with --offload-dir). These tests pin that boundary.
"""

import re
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent


def test_backend_source_has_no_offload_or_cli_dependency():
    # Eval tooling is not part of the web API surface; scan everything else.
    sources = [
        p for p in BACKEND_DIR.rglob("*.py") if "tests" not in p.parts and "eval" not in p.parts
    ]
    assert sources
    for path in sources:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"vexel_cli|VEXEL_OFFLOAD_DIR|--offload-dir|Offloader", text), path.name


def test_prune_endpoint_never_writes_offload_files(monkeypatch, tmp_path):
    from backend import api as api_module
    from backend.api import api

    offload_dir = tmp_path / "offload"
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("VEXEL_OFFLOAD_DIR", str(offload_dir))
    monkeypatch.setattr(api_module.store, "add_event", lambda *a, **k: (_ for _ in ()).throw(AssertionError("stored")))

    long_tool = "Listing workspace batch. " + "entry alpha beta gamma. " * 80
    body = {
        "items": [
            {"id": "sys", "role": "system", "content": "Be concise."},
            {"id": "t1", "role": "tool", "content": long_tool, "step": 1},
            {"id": "t2", "role": "tool", "content": long_tool, "step": 2},
        ]
    }
    response = TestClient(api).post("/v1/prune", json=body)

    assert response.status_code == 200
    data = response.json()
    assert data["after_tokens"] < data["before_tokens"]  # pruning really happened...
    assert "[Vexel offloaded" not in response.text  # ...with no pointer substitution
    assert not offload_dir.exists()  # ...and nothing was persisted
    assert list(cwd.iterdir()) == []
