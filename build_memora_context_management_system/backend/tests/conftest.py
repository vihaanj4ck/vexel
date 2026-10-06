import os
import sys

import pytest

# Runs before test modules import the backend: the module-level store reads
# these at import time, and load_dotenv(override=False) would otherwise point
# the suite at the real Supabase project from the root .env.
os.environ["SUPABASE_URL"] = ""
os.environ["SUPABASE_SECRET_KEY"] = ""

API_MODULE = "build_memora_context_management_system.backend.api"


@pytest.fixture(autouse=True)
def _fresh_rate_limiter():
    """Tests share one TestClient IP; start each test with empty rate buckets."""
    module = sys.modules.get(API_MODULE)
    if module is not None:
        module.rate_limiter.reset()
    yield
