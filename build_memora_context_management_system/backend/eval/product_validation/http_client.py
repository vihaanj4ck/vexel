"""HTTP client for live product validation against a running Memora API."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any


class MemoraHttpClient:
    def __init__(self, base_url: str, timeout_s: float = 600.0):
        self.base = base_url.rstrip("/")
        self.timeout_s = timeout_s

    def _request(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        data = None
        hdrs = {"Content-Type": "application/json", **(headers or {})}
        if body is not None:
            data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}{path}",
            data=data,
            headers=hdrs,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"HTTP {exc.code} {path}: {raw}") from exc

    def session_alive(self, session_id: str, session_token: str) -> bool:
        try:
            self._request(
                "GET",
                f"/v1/sessions/{session_id}",
                headers={"X-Session-Token": session_token},
            )
            return True
        except RuntimeError as exc:
            if "HTTP 404" in str(exc):
                return False
            raise

    def health_ok(self) -> bool:
        try:
            body = self._request("GET", "/v1/health")
            return body.get("status") == "ok"
        except OSError:
            return False

    def create_session(self, label: str) -> tuple[str, str]:
        body = self._request("POST", "/v1/sessions", {"label": label})
        return body["id"], body["session_token"]

    def chat(
        self,
        session_id: str,
        session_token: str,
        items: list[dict[str, Any]],
        *,
        comparison_enabled: bool = False,
        optimize: bool = True,
        use_analyzer: bool = True,
        provider: str = "ollama",
        main_model: str | None = "gpt-oss:20b",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "session_id": session_id,
            "items": items,
            "optimize": optimize,
            "use_analyzer": use_analyzer,
            "comparison_enabled": comparison_enabled,
            "provider": provider,
        }
        if main_model:
            payload["main_model"] = main_model
        return self._request(
            "POST",
            "/v1/chat/completions",
            payload,
            headers={"X-Session-Token": session_token},
        )
