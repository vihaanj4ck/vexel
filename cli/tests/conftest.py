"""The proxy only answers requests that are addressed to this machine, and starlette's
test client calls itself `testserver`. Test modules import `TestClient` after this ran."""

from __future__ import annotations

try:
    from starlette import testclient
except ImportError:  # the offline commands are tested without the proxy's dependencies
    pass
else:
    class LocalTestClient(testclient.TestClient):
        def __init__(self, app, base_url: str = "http://127.0.0.1:4000", **options) -> None:
            super().__init__(app, base_url=base_url, **options)

    testclient.TestClient = LocalTestClient
