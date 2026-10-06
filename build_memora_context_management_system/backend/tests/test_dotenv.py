import os
from pathlib import Path

from build_memora_context_management_system.backend.config import (
    load_local_env,
    settings,
)
from build_memora_context_management_system.backend.storage import SessionStore


def test_default_env_file_is_repository_root(monkeypatch):
    seen = {}

    def fake_load(path, override=False):
        seen["path"] = Path(path)
        seen["override"] = override
        return False

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.config.load_dotenv",
        fake_load,
    )
    assert load_local_env() is False
    assert seen["override"] is False
    assert seen["path"].name == ".env"
    assert (seen["path"].parent / "rxconfig.py").is_file()
    monkeypatch.undo()
    assert load_local_env(seen["path"].parent / "missing.env") is False


def test_dotenv_values_reach_settings_without_overriding_exports(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("MAIN_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("MAIN_LLM_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_LLM_MODEL", raising=False)
    monkeypatch.delenv("MEMORA_ANALYZER_MODEL", raising=False)
    monkeypatch.delenv("MEMORA_TIMEOUT_MS", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("MEMORA_GEMINI_MAX_ATTEMPTS", "2")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "MAIN_LLM_PROVIDER=gemini",
                "MAIN_LLM_MODEL=gemini-2.5-flash",
                "MEMORA_ANALYZER_MODEL=gemini-3.5-flash-lite",
                "MEMORA_TIMEOUT_MS=60000",
                "MEMORA_GEMINI_MAX_ATTEMPTS=3",
                "GEMINI_API_KEY=dotenv-gemini",
                "GOOGLE_API_KEY=dotenv-google",
            ]
        ),
        encoding="utf-8",
    )
    assert load_local_env(env_file)
    config = settings()
    assert config.main_provider == "gemini"
    assert config.main_model == "gemini-2.5-flash"
    assert config.analyzer_model == "gemini-3.5-flash-lite"
    assert config.timeout_ms == 60000
    assert os.getenv("MEMORA_GEMINI_MAX_ATTEMPTS") == "2"
    assert (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")) == (
        "dotenv-gemini"
    )


def test_missing_supabase_values_from_dotenv_stay_in_memory(monkeypatch, tmp_path):
    monkeypatch.delenv("SUPABASE_URL", raising=False)
    monkeypatch.delenv("SUPABASE_SECRET_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("SUPABASE_URL=\nSUPABASE_SECRET_KEY=\n", encoding="utf-8")
    assert load_local_env(env_file)
    assert SessionStore().persistence_status == "not_configured"
