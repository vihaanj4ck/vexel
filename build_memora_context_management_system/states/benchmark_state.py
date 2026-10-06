import reflex as rx
import asyncio
import logging
from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.engine import benchmark, run_llm_benchmark
from build_memora_context_management_system.backend.provider import (
    analyzer_llm_provider,
    main_llm_provider,
)
from build_memora_context_management_system.backend.storage import store


class BenchmarkState(rx.State):
    repeats: int = 3
    mode: str = "deterministic"
    result_mode: str = "deterministic"
    result_repeats: int = 3
    status_note: str = ""
    failures: str = ""
    running: bool = False
    has_result: bool = False
    error: str = ""
    persistence: str = ""
    results: list[dict[str, str | bool]] = []
    warning: bool = False
    task_count: int = 0
    main_model: str = ""
    analyzer_model: str = ""

    @rx.var
    def configured_model_roles(self) -> str:
        config = settings()
        return f"Main · {config.main_model}   /   Analyzer · {config.analyzer_model}"

    @rx.event
    def choose_repeats(self, count: int):
        if (
            count in (3, 4, 5)
            and not self.running
            and self.mode == "deterministic"
        ):
            self.repeats = count
            self.has_result = False

    @rx.event
    def choose_mode(self, mode: str):
        if mode in ("deterministic", "llm") and not self.running:
            self.mode = mode
            self.has_result = False
            self.error = ""
            self.status_note = ""

    @rx.event(background=True)
    async def run_benchmarks(self):
        async with self:
            if self.running:
                return
            self.running = True
            self.error = ""
            self.has_result = False
            mode = self.mode
            count = 3 if mode == "llm" else self.repeats
            self.status_note = (
                "Running the configured main LLM plus eligible Gemini analyzer calls; this can take time and incur charges."
                if mode == "llm"
                else "Executing local deterministic task pairs."
            )
        try:
            config = settings()
            if mode == "llm":
                report = await asyncio.to_thread(
                    run_llm_benchmark,
                    count,
                    config,
                    main_llm_provider(config),
                    max_steps=3,
                    analyzer_provider=analyzer_llm_provider(config),
                )
            else:
                report = await asyncio.to_thread(benchmark, count, config)
            await asyncio.to_thread(store.save_benchmark, report)
            rows = [
                {
                    "task": row["task_id"].replace("-", " ").title(),
                    "baseline": (
                        f"{row['mean_baseline_tokens']:,.0f}"
                        if row["mean_baseline_tokens"] is not None
                        else "Not available — 0 completed pairs"
                    ),
                    "memora": (
                        f"{row['mean_memora_tokens']:,.0f}"
                        if row["mean_memora_tokens"] is not None
                        else "Not available — 0 completed pairs"
                    ),
                    "baseline_ms": (
                        f"{row['mean_baseline_ms']:.2f} ms"
                        if row["mean_baseline_ms"] is not None
                        else "Not available — 0 completed pairs"
                    ),
                    "memora_ms": (
                        f"{row['mean_memora_ms']:.2f} ms"
                        if row["mean_memora_ms"] is not None
                        else "Not available — 0 completed pairs"
                    ),
                    "warning": (
                        row["mean_memora_tokens"] >= row["mean_baseline_tokens"]
                        if mode != "llm" or row["successful_pairs"] > 0
                        else False
                    ),
                    "failed": mode == "llm" and row["successful_pairs"] < count,
                    "details": (
                        f"Completed pairs: {row['successful_pairs']}/{count} · Means of completed pairs only · main usage baseline {row['mean_baseline_main_tokens']:,.0f}, Memora {row['mean_memora_main_tokens']:,.0f} · analyzer overhead {row['mean_memora_analyzer_tokens']:,.0f} (input {row['mean_memora_analyzer_input_tokens']:,.0f} / output {row['mean_memora_analyzer_output_tokens']:,.0f}) · net saved {row['mean_net_tokens_saved']:,.0f} tokens · mean cost baseline {f'${row['mean_baseline_cost_usd']:.6f}' if row['mean_baseline_cost_usd'] is not None else 'not priced'}, Memora {f'${row['mean_memora_cost_usd']:.6f}' if row['mean_memora_cost_usd'] is not None else 'not priced'} · Memora main cost {f'${row['mean_memora_main_cost_usd']:.6f}' if row['mean_memora_main_cost_usd'] is not None else 'not priced'} · analyzer cost {f'${row['mean_memora_analyzer_cost_usd']:.6f}' if row['mean_memora_analyzer_cost_usd'] is not None else 'not priced'}"
                        if mode == "llm" and row["successful_pairs"] > 0
                        else f"Completed pairs: 0/{count} · Not available — 0 completed pairs"
                        if mode == "llm"
                        else ""
                    ),
                    "failure_details": (
                        "; ".join(
                            f"repeat {index + 1}: baseline {run['baseline']['llm_status']} ({run['baseline']['steps']}/3 steps), Memora {run['memora']['llm_status']} ({run['memora']['steps']}/3 steps)"
                            for index, run in enumerate(row["runs"])
                            if run["provider_status"] != "success"
                        )
                        if mode == "llm"
                        else ""
                    ),
                }
                for row in report["tasks"]
            ]
            failed_pairs = (
                sum(count - row["successful_pairs"] for row in report["tasks"])
                if mode == "llm"
                else 0
            )
            async with self:
                self.results = rows
                self.warning = any(
                    row["warning"] and not row["failed"] for row in rows
                )
                self.persistence = store.persistence_status
                self.task_count = report["task_count"]
                self.main_model = report.get("main_model", config.main_model)
                self.analyzer_model = (
                    report.get("analyzer_model") or "Not called"
                )
                self.result_mode = mode
                self.result_repeats = count
                self.failures = (
                    f"{failed_pairs} of {report['task_count'] * count} pairs incomplete"
                    if mode == "llm"
                    else ""
                )
                self.status_note = (
                    "Gemini usage totals include main calls and analyzer overhead. Means include only completed pairs; incomplete attempts are excluded. Task correctness is not assessed."
                    if mode == "llm"
                    else "Prompt estimates and local execution time across ten-step deterministic runs; no model latency."
                )
                if failed_pairs:
                    self.error = f"Provider failures: {failed_pairs} incomplete pairs. Inspect per-task failure statuses; means include only completed pairs."
                self.has_result = True
        except Exception:
            logging.exception("Unexpected error")
            logging.error("Error: benchmark execution failed")
            async with self:
                self.error = "Benchmark unavailable. Check provider configuration or storage and retry; no successful results were recorded."
                self.persistence = store.persistence_status
        finally:
            async with self:
                self.running = False
