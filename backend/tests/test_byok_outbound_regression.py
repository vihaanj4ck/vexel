"""Regression: live BYOK on Groq failed with ``HTTP 404 model_not_found``.

Root cause was not the transport: Groq shut down the curated defaults
``llama-3.3-70b-versatile`` and ``llama-3.1-8b-instant`` on 2026-08-16 and
answers 404 ``model_not_found`` for them. These tests pin the exact outbound
request (URL, Host, SNI, auth, model) for Groq and Gemini so a transport
regression is caught separately from a stale model ID, and check that the
provider's own error code is kept so a "model gone" 404 is no longer
indistinguishable from a wrong-URL 404.
"""

import json

import httpx
import pytest

from backend import provider as provider_mod
from backend import provider_catalog as catalog
from backend.config import Settings
from backend.provider import ProviderFailure, main_llm_provider

_REAL_CLIENT = httpx.Client
GROQ_KEY = "gsk_" + "c" * 52
GEMINI_KEY = "AIza" + "B" * 35
RETIRED_GROQ = ("llama-3.3-70b-versatile", "llama-3.1-8b-instant")


def _byok(provider: str, model: str) -> Settings:
    return Settings(main_provider=provider, main_model=model, byok=True)


def _mock_http(monkeypatch, handler):
    monkeypatch.setattr(
        provider_mod.httpx,
        "Client",
        lambda **kw: _REAL_CLIENT(
            transport=httpx.MockTransport(handler),
            **{k: v for k, v in kw.items() if k != "trust_env"},
        ),
    )


def test_groq_curated_models_exclude_retired_ids():
    models = catalog.CURATED_MODELS["groq"]
    assert models and not set(models) & set(RETIRED_GROQ)
    assert catalog.default_model("groq") == "openai/gpt-oss-120b"


@pytest.mark.parametrize("model", catalog.CURATED_MODELS["groq"])
def test_groq_outbound_request_url_host_sni_and_body(monkeypatch, model):
    seen = {}

    def handler(request: httpx.Request):
        seen["method"] = request.method
        seen["url"] = str(request.url)
        seen["host"] = request.headers["host"]
        seen["sni"] = request.extensions.get("sni_hostname")
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    _mock_http(monkeypatch, handler)
    main_llm_provider(_byok("groq", model)).complete("hello", GROQ_KEY)

    # Fixed official endpoint by name: no IP pinning, no Host/SNI override
    # (pinning applies only to the caller-supplied "custom" provider).
    assert seen["method"] == "POST"
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"
    assert seen["host"] == "api.groq.com"
    assert seen["sni"] is None
    assert seen["auth"] == f"Bearer {GROQ_KEY}"
    assert seen["body"]["model"] == model
    assert seen["body"]["messages"] == [{"role": "user", "content": "hello"}]


def test_gemini_outbound_request_url_host_and_model(monkeypatch):
    seen = {}

    def fake_send(self, request: httpx.Request, **kwargs):
        seen["url"] = str(request.url)
        seen["host"] = request.headers["host"]
        seen["sni"] = request.extensions.get("sni_hostname")
        seen["key"] = request.headers.get("x-goog-api-key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            request=request,
            json={
                "candidates": [
                    {"content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"}
                ],
                "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1, "totalTokenCount": 3},
            },
        )

    monkeypatch.setattr(httpx.Client, "send", fake_send)
    model = catalog.default_model("gemini")
    result = main_llm_provider(_byok("gemini", model)).complete("hello", GEMINI_KEY)

    assert result.text == "ok"
    assert seen["url"] == (
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    )
    assert seen["host"] == "generativelanguage.googleapis.com"
    assert seen["sni"] is None
    assert seen["key"] == GEMINI_KEY
    assert seen["body"]["contents"][0]["parts"][0]["text"] == "hello"


@pytest.mark.parametrize(
    "status,code,category",
    [
        # Groq's answer for a retired model (the failure seen on Render).
        (404, "model_not_found", "model_not_found"),
        # Groq has also reported retirement as 400 model_decommissioned.
        (400, "model_decommissioned", "model_not_found"),
        # A wrong path is still a 404, but the diagnostic now says so.
        (404, "unknown_url", "model_not_found"),
    ],
)
def test_groq_error_code_is_kept_in_diagnostic(monkeypatch, status, code, category):
    _mock_http(
        monkeypatch,
        lambda r: httpx.Response(
            status,
            json={"error": {"message": "irrelevant", "type": "invalid_request_error", "code": code}},
        ),
    )
    with pytest.raises(ProviderFailure) as info:
        main_llm_provider(_byok("groq", "openai/gpt-oss-120b")).complete("x", GROQ_KEY)
    assert info.value.category == category
    diagnostic = info.value.diagnostic.to_dict()
    assert diagnostic["http_status"] == status
    assert diagnostic["provider_status"] == code


def test_unlisted_upstream_code_is_not_logged(monkeypatch):
    _mock_http(
        monkeypatch,
        lambda r: httpx.Response(404, json={"error": {"code": f"weird {GROQ_KEY}"}}),
    )
    with pytest.raises(ProviderFailure) as info:
        main_llm_provider(_byok("groq", "openai/gpt-oss-120b")).complete("x", GROQ_KEY)
    assert info.value.diagnostic.to_dict()["provider_status"] is None
