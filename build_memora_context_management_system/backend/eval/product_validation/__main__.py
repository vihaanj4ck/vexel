"""Run product validation: PM OFF vs PM ON on the real API + Ollama.

Start:

    python -m build_memora_context_management_system.backend.eval.product_validation

Resume a run directory or one arm checkpoint:

    python -m build_memora_context_management_system.backend.eval.product_validation --resume <path>

Inspect without calling the LLM:

    python -m build_memora_context_management_system.backend.eval.product_validation --status <path>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from build_memora_context_management_system.backend.eval.product_validation.harness import (
    DEFAULT_PORT,
    run_live_validation,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Memora hybrid product validation")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument(
        "--resume",
        type=Path,
        help="Run directory or arm checkpoint JSON to continue.",
    )
    parser.add_argument(
        "--status",
        type=Path,
        help="Print checkpoint progress and exit. Does not call the LLM.",
    )
    parser.add_argument(
        "--no-spawn-server",
        action="store_true",
        help="Reserved; validation spawns its own API per arm by default.",
    )
    args = parser.parse_args()
    if args.no_spawn_server:
        print("External server mode is not supported; spawning API per arm.")
    if args.status and args.resume:
        parser.error("use either --status or --resume")
    if args.status:
        run_live_validation(port=args.port, status_only=True, resume=args.status)
        return 0
    run_live_validation(port=args.port, spawn_server=True, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
