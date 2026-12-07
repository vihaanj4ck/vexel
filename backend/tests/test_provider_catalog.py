"""Key-format detection, candidates, overrides and the multi-host probe."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import provider_catalog as c
from backend.provider import (
    OpenAICompatibleProvider,
    main_llm_provider,
)
from backend.config import Settings
from backend.storage import SessionStore

_REAL = httpx.Client


def A(n, ch="a"):
    return ch * n


HEX = "0123456789abcdef"


def hexs(n):
    return (HEX * 10)[:n]


DISTINCT = [
    ("anthropic", "sk-ant-api03-" + A(60)),
    ("anthropic", "sk-ant-" + A(40, "Z")),
    ("openai", "sk-proj-" + A(40, "Q")),
    ("openai", "sk-svcacct-" + A(40)),
    ("openai", "sk-admin-" + A(40)),
    ("openai", "sk-" + A(20) + "T3BlbkFJ" + A(20)),  # legacy, beats the 48-alnum group
    ("gemini", "AIza" + A(35, "B")),
    ("groq", "gsk_" + A(48)),
    ("groq", "gsk_" + A(56, "x")),
    ("openrouter", "sk-or-v1-" + hexs(64)),
    ("xai", "xai-" + A(48)),
    ("xai", "xai-" + A(80, "k")),
    ("perplexity", "pplx-" + A(48)),
    ("huggingface", "hf_" + A(34)),
    ("fireworks", "fw_" + A(24)),
    ("nvidia", "nvapi-" + A(64)),
    ("cerebras", "csk-" + A(48)),
    ("together", "tgp_v1_" + A(32)),
    ("together", hexs(64)),
]


@pytest.mark.parametrize("provider,key", DISTINCT)
def test_distinct_formats_match_one_provider(provider, key):
    m = c.match_key(key)
    assert (m.provider, m.candidates, m.message) == (provider, (), None)
    assert m.provider in c.OPENAI_COMPATIBLE + ("anthropic", "gemini")


AMBIGUOUS = [
    ("sk-" + hexs(32), "deepseek", ("deepseek", "moonshot", "dashscope", "minimax")),
    ("sk-" + A(48, "Z"), "siliconflow", ("siliconflow", "moonshot", "openai")),
    (A(32, "Z"), "mistral", ()),
    (A(40, "Z"), "cohere", ()),
    ("12345678-1234-1234-1234-123456789abc", "sambanova", ()),
]


@pytest.mark.parametrize("key,default,candidates", AMBIGUOUS)
def test_ambiguous_and_prefixless_formats_pick_a_default(key, default, candidates):
    m = c.match_key(key)
    assert m.provider == default and m.candidates == candidates
    for candidate in candidates:
        assert c.match_key(key, override=candidate).provider == candidate
    # An override that is not a candidate for this key is ignored.
    assert c.match_key(key, override="anthropic").provider == default


def test_override_is_ignored_for_unambiguous_keys():
    assert c.match_key("gsk_" + A(48), override="deepseek").provider == "groq"


@pytest.mark.parametrize(
    "key",
    ["sk_" + hexs(48), "r8_" + A(37, "Z"), "AKIA" + "ABCDEFGHIJKLMNOP"],
)
def test_unsupported_formats_are_blocked_with_a_message(key):
    m = c.match_key(key)
    assert m.provider == "unsupported" and m.message
    assert "Bedrock" in m.message if key.startswith("AKIA") else "Replicate" in m.message


@pytest.mark.parametrize(
    "key",
    ["sk-abc", "gsk_short", "AIzaShort", "hello world", hexs(32), "sk-ant-short", "xai-short", "sk-" + A(47)],
)
def test_everything_else_is_unrecognized(key):
    m = c.match_key(key)
    assert m.provider == "unknown" and m.message is None


def test_empty_and_whitespace_mean_ollama():
    for key in ("", "   ", None):
        assert c.match_key(key).provider == "ollama"


def test_registry_is_consistent():
    for pid, spec in c.REGISTRY.items():
        assert spec.models and spec.id == pid
        if spec.dialect == "openai":
            assert spec.base_url.startswith("https://") and spec.models_url
            assert c.CHAT_URLS[pid] == spec.base_url + "/chat/completions"
    assert c.CHAT_URLS["anthropic"] == "https://api.anthropic.com/v1/messages"
    assert c.CHAT_URLS["perplexity"] == "https://api.perplexity.ai/chat/completions"
    assert c.CHAT_URLS["cohere"] == "https://api.cohere.ai/compatibility/v1/chat/completions"
    assert c.default_model("openrouter") == "anthropic/claude-sonnet-4.5"
    assert c.default_model("deepseek") == "deepseek-chat"
    assert set(c.OPENAI_COMPATIBLE).isdisjoint({"gemini", "anthropic", "ollama"})
    # Every model name passes the request validator.
    import re

    from backend.security import MODEL_NAME_PATTERN

    for models in c.CURATED_MODELS.values():
        for model in models:
            assert re.fullmatch(MODEL_NAME_PATTERN, model) and len(model) <= 120


def _client(handler):
    return _REAL(transport=httpx.MockTransport(handler))


def test_probe_uses_each_providers_own_models_url():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"data": [{"id": c.CURATED_MODELS["xai"][1]}]})

    d = c.probe("xai-" + A(48), client=_client(handler))
    assert seen["url"] == "https://api.x.ai/v1/models" and seen["auth"] == "Bearer xai-" + A(48)
    assert (d.provider, d.valid, d.models, d.source) == ("xai", True, ("grok-3",), "live")


def test_probe_override_switches_the_probed_host():
    key = "sk-" + hexs(32)
    urls = []

    def handler(request):
        urls.append(str(request.url))
        return httpx.Response(200, json={"data": [{"id": "kimi-latest"}]})

    d = c.probe(key, override="moonshot", client=_client(handler))
    assert urls == ["https://api.moonshot.ai/v1/models"]
    assert d.provider == "moonshot" and d.models == ("kimi-latest",)
    assert [x["provider"] for x in d.to_dict()["candidates"]] == ["deepseek", "moonshot", "dashscope", "minimax"]
    assert json.dumps(d.to_dict()).find(key) == -1


@pytest.mark.parametrize("status", [404, 405])
def test_perplexity_without_models_endpoint_is_unverified_not_invalid(status):
    d = c.probe("pplx-" + A(48), client=_client(lambda r: httpx.Response(status)))
    assert d.valid is None and d.models == c.CURATED_MODELS["perplexity"] and d.source == "curated"


def test_openrouter_is_verified_through_its_auth_endpoint():
    urls = []

    def ok(request):
        urls.append(str(request.url))
        return httpx.Response(200, json={"data": {"label": "x"}})

    key = "sk-or-v1-" + hexs(64)
    d = c.probe(key, client=_client(ok))
    assert urls == ["https://openrouter.ai/api/v1/auth/key"]
    assert d.valid is True and d.models == c.CURATED_MODELS["openrouter"]
    assert c.probe(key, client=_client(lambda r: httpx.Response(401))).valid is False
    assert c.probe(key, client=_client(lambda r: httpx.Response(500))).valid is None


def test_probe_unsupported_and_unknown_never_touch_the_network():
    def boom(request):
        raise AssertionError("network used")

    for key in ("r8_" + A(37, "Z"), "nonsense"):
        d = c.probe(key, client=_client(boom))
        assert d.models == () and d.valid is False and d.default_model is None
    d = c.probe("AKIA" + "ABCDEFGHIJKLMNOP", client=_client(boom))
    assert d.provider == "unsupported" and "Bedrock" in d.message


def test_probe_narrows_to_server_allowlist():
    allowed = {"openai": ("gpt-4o", "gpt-4o-mini")}
    d = c.probe(
        "sk-proj-" + A(40),
        allowed,
        client=_client(lambda r: httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}, {"id": "o4-mini"}]})),
    )
    assert d.models == ("gpt-4o-mini",)


@pytest.mark.parametrize("provider", [p for p in c.OPENAI_COMPATIBLE])
def test_openai_compatible_provider_targets_catalog_url(monkeypatch, provider):
    from backend import provider as pm

    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["model"] = json.loads(request.content)["model"]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1},
            },
        )

    monkeypatch.setattr(
        pm.httpx, "Client", lambda **kw: _REAL(transport=httpx.MockTransport(handler), timeout=kw["timeout"])
    )
    model = c.default_model(provider)
    p = main_llm_provider(Settings(main_provider=provider, main_model=model))
    assert isinstance(p, OpenAICompatibleProvider)
    r = p.complete("hi", "k" * 20)
    assert r.text == "ok" and r.total_tokens == 4
    assert seen == {"url": c.CHAT_URLS[provider], "auth": "Bearer " + "k" * 20, "model": model}


def test_detect_endpoint_accepts_override_and_reports_candidates(monkeypatch):
    import importlib

    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "")
    module = importlib.import_module("backend.api")
    monkeypatch.setattr(module, "store", SessionStore())
    urls = []
    real_probe = c.probe

    def routed(key, allowed=None, client=None, override=None):
        return real_probe(
            key,
            allowed,
            client=_client(lambda r: (urls.append(str(r.url)), httpx.Response(200, json={"data": [{"id": "qwen-max"}]}))[1]),
            override=override,
        )

    monkeypatch.setattr(module, "probe_provider", routed)
    client = TestClient(module.api)
    key = "sk-" + hexs(32)
    default = client.post("/v1/providers/detect", json={"api_key": key}).json()
    assert default["provider"] == "deepseek" and len(default["candidates"]) == 4
    over = client.post("/v1/providers/detect", json={"api_key": key, "provider_override": "dashscope"})
    assert over.status_code == 200 and over.json()["provider"] == "dashscope"
    assert over.json()["models"] == ["qwen-max"] and key not in over.text
    assert urls[-1] == "https://dashscope-intl.aliyuncs.com/compatible-mode/v1/models"
    bad = client.post("/v1/providers/detect", json={"api_key": key, "provider_override": "Bad Value!"})
    assert bad.status_code == 422
    blocked = client.post("/v1/providers/detect", json={"api_key": "r8_" + A(37, "Z")}).json()
    assert blocked["provider"] == "unsupported" and blocked["message"] and blocked["models"] == []


def test_alias_matching_only_accepts_dated_snapshots():
    assert c._available("gpt-4o", ["gpt-4o-2024-08-06"])
    assert c._available("claude-sonnet-4-5", ["claude-sonnet-4-5-20250929"])
    assert not c._available("gpt-4o", ["gpt-4o-mini"])
    assert not c._available("o4-mini", ["o4-mini-high"])


# ---- Gemini "AQ." keys + the custom OpenAI-compatible provider ---------------

AQ_KEY = "AQ.Ab8RN6Jexample-Key_value.0123456789abcdefXYZ"


@pytest.mark.parametrize(
    "key",
    [AQ_KEY, "AQ." + "a" * 20, "AQ." + "Z0._-" * 12, "AIza" + "B" * 35],
)
def test_gemini_accepts_both_aiza_and_aq_key_formats(key):
    assert c.detect_provider(key) == "gemini"
    assert c.match_key(key).candidates == ()


@pytest.mark.parametrize("key", ["AQ.short", "AQ." + "a" * 19, "AQ" + "a" * 30, "aq." + "a" * 30])
def test_malformed_aq_keys_are_not_gemini(key):
    assert c.detect_provider(key) != "gemini"


def test_aq_key_is_probed_with_x_goog_api_key_on_the_native_gemini_host():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"models": [{"name": "models/gemini-2.5-flash", "supportedGenerationMethods": ["generateContent"]}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = c.probe(AQ_KEY, client=client)
    assert result.provider == "gemini" and result.valid is True
    request = seen[0]
    assert request.url.host == "generativelanguage.googleapis.com"
    assert request.url.path == "/v1beta/models"
    assert request.headers["x-goog-api-key"] == AQ_KEY
    assert "authorization" not in request.headers  # not the OpenAI-compat dialect
    assert AQ_KEY not in str(request.url)  # never in the URL/query string


def test_gemini_chat_uses_the_native_sdk_with_x_goog_api_key_for_aq_keys():
    from google import genai

    client = genai.Client(api_key=AQ_KEY)
    api = client._api_client
    assert api.vertexai in (None, False)
    assert api._http_options.base_url.startswith("https://generativelanguage.googleapis.com")
    assert dict(api._http_options.headers)["x-goog-api-key"] == AQ_KEY
    # Gemini is served by the native adapter, never the OpenAI-compatible one.
    assert "gemini" not in c.OPENAI_COMPATIBLE and "gemini" not in c.CHAT_URLS


@pytest.mark.parametrize(
    "provider,key",
    [
        ("groq", "gsk_" + "a" * 48),
        ("xai", "xai-" + "a" * 48),
        ("fireworks", "fw_" + "a" * 24),
        ("perplexity", "pplx-" + "a" * 48),
        ("huggingface", "hf_" + "a" * 34),
        ("nvidia", "nvapi-" + "a" * 64),
    ],
)
def test_distinct_prefix_openai_compatible_providers_are_registered(provider, key):
    assert c.detect_provider(key) == provider
    assert provider in c.OPENAI_COMPATIBLE
    assert c.CHAT_URLS[provider].startswith("https://")


def test_custom_provider_is_chat_selectable_but_never_auto_detected():
    assert c.CUSTOM_PROVIDER == "custom"
    assert "custom" in c.CHAT_PROVIDERS and "custom" in c.HTTP_PROVIDERS
    assert "custom" not in c.REGISTRY and "custom" not in c.OPENAI_COMPATIBLE
    assert "custom" not in c.CHAT_URLS  # no fixed host to point at
    for key in ("", "not-a-known-format", "sk-" + "a" * 20, AQ_KEY):
        assert c.detect_provider(key) != "custom"


def _custom_settings(base_url="https://llm.example.com/v1", **kw):
    return Settings(
        main_provider="custom", main_model="my-model", custom_base_url=base_url, **kw
    )


def _public_dns(monkeypatch, address="93.184.216.34"):
    from backend import security

    monkeypatch.setattr(
        security.socket,
        "getaddrinfo",
        lambda host, port, **kw: [(2, 1, 6, "", (address, port))],
    )


class _RecordingClient:
    posts: list = []
    inits: list = []

    def __init__(self, **kwargs):
        type(self).inits.append(kwargs)

    def post(self, url, headers=None, json=None, **kwargs):
        type(self).posts.append({"url": url, "headers": headers, "json": json, **kwargs})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
        )

    def close(self):
        pass


@pytest.fixture
def recording_client(monkeypatch):
    _RecordingClient.posts, _RecordingClient.inits = [], []
    monkeypatch.setattr("backend.provider.httpx.Client", _RecordingClient)
    return _RecordingClient


def test_custom_requests_use_the_validated_base_url_bearer_key_and_pinned_address(
    monkeypatch, recording_client
):
    _public_dns(monkeypatch)
    provider = main_llm_provider(_custom_settings())
    assert isinstance(provider, OpenAICompatibleProvider) and provider.kind == "custom"
    result = provider.complete("hi", api_key="byok-secret-token-123")
    assert result.text == "hello"
    post = recording_client.posts[0]
    # Connects to the verified address; the real name travels as Host + SNI.
    assert post["url"] == "https://93.184.216.34/v1/chat/completions"
    assert post["headers"]["Authorization"] == "Bearer byok-secret-token-123"
    assert post["headers"]["Host"] == "llm.example.com"
    assert post["extensions"] == {"sni_hostname": "llm.example.com"}
    assert post["json"]["model"] == "my-model"
    assert recording_client.inits[0]["follow_redirects"] is False
    assert recording_client.inits[0]["trust_env"] is False


def test_custom_key_is_never_logged_or_kept_on_the_provider(monkeypatch, recording_client, caplog):
    _public_dns(monkeypatch)
    provider = main_llm_provider(_custom_settings())
    with caplog.at_level("DEBUG"):
        provider.complete("hi", api_key="byok-secret-token-123")
    assert "byok-secret-token-123" not in caplog.text
    assert "byok-secret-token-123" not in repr(vars(provider))


def test_custom_ipv6_address_is_bracketed_in_the_pinned_url(monkeypatch, recording_client):
    _public_dns(monkeypatch, "2606:4700:4700::1111")
    main_llm_provider(_custom_settings()).complete("hi", api_key="k" * 12)
    assert recording_client.posts[0]["url"] == "https://[2606:4700:4700::1111]/v1/chat/completions"


def test_custom_dns_rebinding_to_a_private_address_is_refused_at_connect_time(
    monkeypatch, recording_client
):
    from backend import security
    from backend.provider import ProviderFailure

    # The API-boundary check saw a public address; by connect time the name
    # points at the cloud metadata service.
    _public_dns(monkeypatch)
    provider = main_llm_provider(_custom_settings())
    monkeypatch.setattr(
        security.socket, "getaddrinfo",
        lambda host, port, **kw: [(2, 1, 6, "", ("169.254.169.254", port))],
    )
    with pytest.raises(ProviderFailure) as failure:
        provider.complete("hi", api_key="k" * 12)
    assert failure.value.category == "invalid_request"
    assert recording_client.posts == []  # nothing was sent anywhere


@pytest.mark.parametrize("bad", [None, "", "http://llm.example.com/v1", "https://127.0.0.1/v1"])
def test_custom_provider_refuses_to_construct_without_a_valid_https_base_url(bad):
    if bad == "https://127.0.0.1/v1":
        # Syntactically fine; the address check happens at request time.
        main_llm_provider(_custom_settings(bad))
        return
    with pytest.raises(ValueError):
        main_llm_provider(_custom_settings(bad))
