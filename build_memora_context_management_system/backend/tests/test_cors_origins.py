import importlib

from fastapi.testclient import TestClient


def test_cors_allows_localhost_and_loopback_origins(monkeypatch):
    monkeypatch.setenv(
        "MEMORA_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://127.0.0.1:3001",
    )
    import build_memora_context_management_system.backend.api as api_module

    importlib.reload(api_module)
    client = TestClient(api_module.api)
    for origin in (
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:3001",
    ):
        response = client.get("/v1/health", headers={"Origin": origin})
        assert response.status_code == 200
        assert response.headers.get("access-control-allow-origin") == origin
