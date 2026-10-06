import argparse
import json
import os
import sys
import time

from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.optimizer import _validate_analyzer
from build_memora_context_management_system.backend.provider import (
    GeminiProvider,
    ProviderFailure,
    safe_failure_category,
)
import logging


def run(role: str = "both") -> int:
    config = settings()
    source = (
        "GEMINI_API_KEY"
        if os.getenv("GEMINI_API_KEY")
        else "GOOGLE_API_KEY"
        if os.getenv("GOOGLE_API_KEY")
        else "none"
    )
    results = []
    for current in ("main", "analyzer") if role == "both" else (role,):
        model = (
            config.main_model if current == "main" else config.analyzer_model
        )
        item = ContextItem(
            id="protected-probe",
            role="system",
            content="Keep this requirement.",
        )
        row = {
            "role": current,
            "model": model
            if model.replace("-", "")
            .replace(".", "")
            .replace("_", "")
            .isalnum()
            else "invalid_model",
            "credential_source": source,
            "credential_present": source != "none",
            "endpoint": "Gemini generateContent",
        }
        started = time.perf_counter()
        try:
            reply = GeminiProvider(config, current).complete(
                "State one debugging hypothesis without claiming verification."
                if current == "main"
                else 'Return only JSON: {"decisions":[{"id":"protected-probe","action":"KEEP"}]}',
                json_mode=current == "analyzer",
            )
            valid = True
            if current == "analyzer":
                try:
                    valid = _validate_analyzer([item], reply.text) == {
                        "protected-probe": "KEEP"
                    }
                except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                    logging.exception("Unexpected error")
                    valid = False
            row.update(
                {
                    "status": "success"
                    if valid
                    else "invalid_analyzer_decision",
                    "elapsed_ms": round(
                        (time.perf_counter() - started) * 1000, 4
                    ),
                    "attempts": reply.attempts,
                    "usage_status": "complete"
                    if reply.usage_complete
                    else "incomplete",
                }
            )
            if current == "analyzer":
                row["analyzer_valid_decision"] = valid
            if reply.usage_complete:
                row["usage"] = {
                    "input_tokens": reply.input_tokens,
                    "output_tokens": reply.output_tokens,
                    "total_tokens": reply.total_tokens,
                    "candidates_tokens": reply.candidates_tokens,
                    "thoughts_tokens": reply.thoughts_tokens,
                }
        except ProviderFailure as error:
            logging.exception("Unexpected error")
            row.update(
                {
                    "status": "failed",
                    "category": safe_failure_category(error.category),
                    "usage_status": "incomplete",
                }
            )
            if error.diagnostic:
                row.update(error.diagnostic.to_dict())
        results.append(row)
    print(json.dumps({"results": results}, separators=(",", ":")))
    return 0 if all(row["status"] == "success" for row in results) else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Server-only Gemini role smoke test"
    )
    parser.add_argument(
        "--role", choices=("both", "main", "analyzer"), default="both"
    )
    arguments = parser.parse_args()
    sys.exit(run(arguments.role))


if __name__ == "__main__":
    main()
