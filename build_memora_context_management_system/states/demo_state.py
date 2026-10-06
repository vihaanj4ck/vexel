import reflex as rx
import asyncio
import logging
from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.engine import run_pair, run_llm_pair, task_info
from build_memora_context_management_system.backend.provider import (
    analyzer_llm_provider,
    main_llm_provider,
)
from build_memora_context_management_system.backend.storage import store


class DemoState(rx.State):
    task_id: str = "null-config-crash"
    probe: bool = False
    mode: str = "deterministic"
    result_mode: str = "deterministic"
    steps: int = 3
    running: bool = False
    has_result: bool = False
    error: str = ""
    persistence: str = ""
    provider_status: str = ""
    main_model: str = ""
    analyzer_model: str = ""

    @rx.var
    def configured_model_roles(self) -> str:
        config = settings()
        return f"Main · {config.main_model}   /   Analyzer · {config.analyzer_model}"

    main_cost: str = ""
    analyzer_cost: str = ""
    probe_detail: str = ""
    baseline_tokens: str = ""
    memora_tokens: str = ""
    baseline_ms: str = ""
    memora_ms: str = ""
    baseline_cost: str = ""
    memora_cost: str = ""
    baseline_reacquisitions: str = ""
    memora_reacquisitions: str = ""
    baseline_reacquisition_tokens: str = ""
    memora_reacquisition_tokens: str = ""
    decision_count: str = ""
    session_id: str = ""
    events: list[dict[str, str]] = []
    savings_warning: bool = False
    status_note: str = ""
    baseline_status: str = ""
    memora_status: str = ""
    baseline_steps: str = ""
    memora_steps: str = ""
    baseline_main_input: str = ""
    baseline_main_output: str = ""
    memora_main_input: str = ""
    memora_main_output: str = ""
    analyzer_input: str = ""
    analyzer_output: str = ""
    analyzer_calls: str = ""
    baseline_total: str = ""
    memora_total: str = ""
    net_saved: str = ""
    baseline_main_latency: str = ""
    memora_main_latency: str = ""
    analyzer_latency: str = ""
    keep_count: str = ""
    compress_count: str = ""
    drop_count: str = ""
    roi_note: str = ""

    def _recorded_count(self, count: int, usage_status: str) -> str:
        return (
            f"{count:,} (recorded only)"
            if usage_status == "incomplete"
            else f"{count:,}"
        )

    def _display_total(self, total: int | None) -> str:
        return (
            f"{total:,}"
            if total is not None
            else "Unavailable — incomplete usage"
        )

    @rx.event
    def choose_mode(self, mode: str):
        if mode in ("deterministic", "llm") and not self.running:
            self.mode = mode
            self.has_result = False
            self.error = ""
            self.status_note = ""

    @rx.event
    def choose_steps(self, steps: int):
        if steps in (1, 3, 5, 10) and not self.running:
            self.steps = steps
            self.has_result = False

    @rx.event
    def choose_task(self, task_id: str):
        if not self.running and task_info(task_id) is not None:
            self.task_id = task_id
            self.has_result = False
            self.error = ""

    @rx.event
    def toggle_probe(self):
        if not self.running and self.mode == "deterministic":
            self.probe = not self.probe

    @rx.event(background=True)
    async def run_demo(self):
        async with self:
            if self.running:
                return
            self.running = True
            self.error = ""
            self.has_result = False
            task_id = self.task_id
            probe = self.probe
            mode = self.mode
            steps = self.steps
            self.status_note = ""
        try:
            task = task_info(task_id)
            if task is None:
                raise ValueError("Unknown task")
            config = settings()
            session = await asyncio.to_thread(store.create, f"Demo: {task_id}")
            if mode == "llm":
                result = await asyncio.to_thread(
                    run_llm_pair,
                    task,
                    config,
                    main_llm_provider(config),
                    store,
                    session["id"],
                    max_steps=steps,
                    analyzer_provider=analyzer_llm_provider(config),
                )
            else:
                result = await asyncio.to_thread(
                    run_pair,
                    task,
                    config,
                    store,
                    session["id"],
                    main_llm_provider(config) if probe else None,
                )
            stored = await asyncio.to_thread(store.get_events, session["id"])
            decisions = [
                event
                for event in stored
                if event.get("type") == "decision"
                and event.get("variant") == "memora"
            ]
            rows = [
                {
                    "step": str(event.get("step", 0) + 1),
                    "kind": f"{str(event.get('variant', '')).upper()} · {str(event.get('type', '')).upper()}"
                    if mode == "llm"
                    else str(event.get("type", "")).upper(),
                    "detail": (
                        f"{event.get('item_id', '')} · {event.get('action', '')} · {event.get('reason', '')}"
                        if event.get("type") == "decision"
                        else f"ROI {event.get('roi_status', '')} · {event.get('status', '')} · analyzer calls {event.get('analyzer_calls', 0)}"
                        if event.get("type") == "optimization"
                        else f"{event.get('item_id', '')} · {event.get('tokens', 0)} tokens recovered"
                        if event.get("type") == "reacquisition"
                        else f"{event.get('llm_status', '')} · {event.get('input_tokens', 0)} input / {event.get('output_tokens', 0)} output / {event.get('total_tokens', 0)} total tokens"
                        if mode == "llm"
                        else f"{event.get('prompt_tokens', 0)} estimated prompt tokens · {event.get('context_items', 0)} context items"
                    ),
                    "variant": str(event.get("variant", "")),
                }
                for event in stored
                if (
                    event.get("variant") == "memora"
                    or mode == "llm"
                    and event.get("variant") == "baseline"
                )
                and event.get("type")
                in ("optimization", "decision", "reacquisition", "execution")
            ]
            baseline = result["baseline"]
            memora = result["memora"]
            usage = result["provider_usage"]
            probe_detail = (
                f"Separate provider probe · {usage['input_tokens']} input / {usage['output_tokens']} output tokens · {usage['latency_ms']:.1f} ms latency"
                if usage
                else "No successful provider probe usage available."
            )
            roi_statuses = [
                str(event.get("roi_status", ""))
                for event in stored
                if event.get("variant") == "memora"
                and event.get("type") == "optimization"
            ]
            failed = mode == "llm" and result["provider_status"] != "success"
            async with self:
                self.session_id = session["id"]
                self.result_mode = mode
                self.persistence = store.persistence_status
                self.status_note = (
                    f"Real Gemini comparison · {steps} requested steps per arm. Provider usage includes analyzer overhead. Only null-config-crash has a lexical rubric score; it does not verify a fix. Incomplete usage counts are recorded only, not proof of zero usage on failed requests."
                    if mode == "llm"
                    else "Deterministic ten-step local simulation. Prompt tokens are estimates and execution time is local, not model latency."
                )
                self.provider_status = result["provider_status"]
                self.main_model = config.main_model
                self.analyzer_model = (
                    config.analyzer_model if mode == "llm" else "Not called"
                )
                self.main_cost = (
                    f"${memora['main_cost_usd']:.6f}"
                    if mode == "llm" and memora["main_cost_usd"] is not None
                    else "Unavailable — incomplete usage"
                    if mode == "llm"
                    and memora["main_usage_status"] == "incomplete"
                    else "Not priced"
                )
                self.analyzer_cost = (
                    f"${memora['analyzer_cost_usd']:.6f}"
                    if mode == "llm" and memora["analyzer_cost_usd"] is not None
                    else "Unavailable — incomplete usage"
                    if mode == "llm"
                    and memora["analyzer_usage_status"] == "incomplete"
                    and memora["analyzer_calls"]
                    else "Not priced"
                )
                self.probe_detail = probe_detail
                self.baseline_tokens = f"{baseline['prompt_tokens']:,}"
                self.memora_tokens = f"{memora['prompt_tokens']:,}"
                self.baseline_ms = f"{baseline['execution_ms']:.2f} ms"
                self.memora_ms = f"{memora['execution_ms']:.2f} ms"
                self.baseline_cost = (
                    f"${baseline['estimated_cost_usd']:.6f}"
                    if baseline["estimated_cost_usd"] is not None
                    else "Unavailable — incomplete usage"
                    if mode == "llm"
                    and baseline["usage_status"] == "incomplete"
                    else "Not configured"
                )
                self.memora_cost = (
                    f"${memora['estimated_cost_usd']:.6f}"
                    if memora["estimated_cost_usd"] is not None
                    else "Unavailable — incomplete usage"
                    if mode == "llm" and memora["usage_status"] == "incomplete"
                    else "Not configured"
                )
                self.baseline_reacquisitions = str(baseline["reacquisitions"])
                self.memora_reacquisitions = str(memora["reacquisitions"])
                self.baseline_reacquisition_tokens = str(
                    baseline["reacquisition_tokens"]
                )
                self.memora_reacquisition_tokens = str(
                    memora["reacquisition_tokens"]
                )
                self.decision_count = str(len(decisions))
                self.events = rows
                self.savings_warning = (
                    memora["total_tokens"] >= baseline["total_tokens"]
                    if mode == "llm"
                    and not failed
                    and baseline["total_tokens"] is not None
                    and memora["total_tokens"] is not None
                    else memora["prompt_tokens"] >= baseline["prompt_tokens"]
                    if mode == "deterministic"
                    else False
                )
                if mode == "llm":
                    self.baseline_status = baseline["llm_status"]
                    self.memora_status = memora["llm_status"]
                    self.baseline_steps = f"{baseline['steps']}/{steps}"
                    self.memora_steps = f"{memora['steps']}/{steps}"
                    self.baseline_main_input = self._recorded_count(
                        baseline["main_input_tokens"], baseline["usage_status"]
                    )
                    self.baseline_main_output = self._recorded_count(
                        baseline["main_output_tokens"], baseline["usage_status"]
                    )
                    self.memora_main_input = self._recorded_count(
                        memora["main_input_tokens"], memora["usage_status"]
                    )
                    self.memora_main_output = self._recorded_count(
                        memora["main_output_tokens"], memora["usage_status"]
                    )
                    self.analyzer_input = self._recorded_count(
                        memora["analyzer_input_tokens"], memora["usage_status"]
                    )
                    self.analyzer_output = self._recorded_count(
                        memora["analyzer_output_tokens"], memora["usage_status"]
                    )
                    self.analyzer_calls = str(memora["analyzer_calls"])
                    self.baseline_total = self._display_total(
                        baseline["total_tokens"]
                    )
                    self.memora_total = self._display_total(
                        memora["total_tokens"]
                    )
                    self.net_saved = (
                        f"{result['net_tokens_saved']:,}"
                        if result["net_tokens_saved"] is not None
                        else "Not comparable — incomplete runs"
                    )
                    self.baseline_main_latency = (
                        f"{baseline['main_latency_ms']:.2f} ms"
                    )
                    self.memora_main_latency = (
                        f"{memora['main_latency_ms']:.2f} ms"
                    )
                    self.analyzer_latency = (
                        f"{memora['analyzer_latency_ms']:.2f} ms"
                    )
                    self.keep_count = str(memora["keep_count"])
                    self.compress_count = str(memora["compress_count"])
                    self.drop_count = str(memora["drop_count"])
                    self.roi_note = (
                        ", ".join(dict.fromkeys(roi_statuses))
                        or "No optimization steps recorded"
                    )
                    if failed:
                        self.error = f"Gemini comparison incomplete: baseline {baseline['llm_status']} ({baseline['steps']}/{steps} steps); Memora {memora['llm_status']} ({memora['steps']}/{steps} steps). Recorded-only usage (if any) is shown below; failed requests did not provide complete usage. Not a comparable result."
                self.has_result = True
        except Exception:
            logging.exception("Unexpected error")
            logging.error("Error: demo execution failed")
            async with self:
                self.error = "Comparison unavailable. Check provider configuration or storage and retry; no successful results were recorded."
                self.persistence = store.persistence_status
        finally:
            async with self:
                self.running = False
