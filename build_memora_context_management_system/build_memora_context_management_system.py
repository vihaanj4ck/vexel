import reflex as rx
from build_memora_context_management_system.components.shell import (
    shell,
    panel,
    page_intro,
    section_title,
    eyebrow,
    status_note,
)
from build_memora_context_management_system.states.demo_state import DemoState
from build_memora_context_management_system.states.session_state import SessionState
from build_memora_context_management_system.states.benchmark_state import BenchmarkState


PRIMARY = "inline-flex items-center justify-center gap-2 rounded-lg bg-[#75e0bb] px-5 py-3 text-sm font-semibold text-[#0a0f12] transition-colors hover:bg-[#a2f2d5] focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[#75e0bb] disabled:cursor-not-allowed disabled:opacity-50"
SECONDARY = "inline-flex items-center justify-center gap-2 rounded-lg border border-[#365057] bg-[#121e22] px-5 py-3 text-sm font-semibold text-[#d6e5e2] transition-colors hover:border-[#75e0bb] hover:text-[#75e0bb] focus-visible:outline-2 focus-visible:outline-[#75e0bb]"


def index() -> rx.Component:
    return shell(
        rx.el.div(
            rx.el.section(
                rx.el.div(
                    eyebrow("CONTEXT MANAGEMENT / BUILT TO BE INSPECTED"),
                    rx.el.h1(
                        "Keep the signal. Cut the repeat.",
                        class_name="max-w-3xl text-5xl font-semibold leading-[1.1] tracking-tight text-[#eaf5f1] md:text-7xl",
                    ),
                    rx.el.p(
                        "Memora is a safety-first context management experiment for long-running agent workflows. It preserves critical context, removes verified repetition and makes every decision inspectable.",
                        class_name="mt-7 max-w-2xl text-base leading-8 text-[#a8b9bd] md:text-lg",
                    ),
                    rx.el.div(
                        rx.el.a(
                            "Run the local demo",
                            rx.icon("arrow-up-right", class_name="h-4 w-4"),
                            href="/demo",
                            class_name=PRIMARY,
                        ),
                        rx.el.a(
                            "Explore the pipeline",
                            rx.icon("arrow-right", class_name="h-4 w-4"),
                            href="/architecture",
                            class_name=SECONDARY,
                        ),
                        class_name="mt-9 flex flex-wrap gap-3",
                    ),
                    class_name="flex flex-col justify-center",
                ),
                rx.el.div(
                    rx.el.div(
                        rx.el.span("01 / INSPECT", class_name="text-[#75e0bb]"),
                        rx.el.span(
                            "context items", class_name="text-[#8ba0a6]"
                        ),
                        class_name="flex justify-between font-mono text-xs",
                    ),
                    rx.el.div(
                        rx.el.span(
                            "USER / SYSTEM", class_name="text-[#75e0bb]"
                        ),
                        rx.el.span("KEEP", class_name="text-[#75e0bb]"),
                        class_name="mt-5 flex justify-between rounded-lg border border-[#365057] bg-[#162327] p-4 font-mono text-xs",
                    ),
                    rx.el.div(
                        rx.el.span("ERROR / PATH", class_name="text-[#75e0bb]"),
                        rx.el.span("KEEP", class_name="text-[#75e0bb]"),
                        class_name="mt-2 flex justify-between rounded-lg border border-[#365057] bg-[#162327] p-4 font-mono text-xs",
                    ),
                    rx.el.div(
                        rx.el.span(
                            "REPEATED OBSERVATION", class_name="text-[#a8b9bd]"
                        ),
                        rx.el.span("DROP", class_name="text-[#f3bb6e]"),
                        class_name="mt-2 flex justify-between rounded-lg border border-[#365057] bg-[#162327] p-4 font-mono text-xs",
                    ),
                    rx.el.div(
                        rx.icon(
                            "corner-down-right",
                            class_name="h-4 w-4 text-[#75e0bb]",
                        ),
                        rx.el.span(
                            "Reversible event recorded",
                            class_name="text-[#9cadb2]",
                        ),
                        class_name="mt-6 flex items-center gap-2 font-mono text-xs",
                    ),
                    class_name="rounded-2xl border border-[#365057] bg-[#10191d] p-6 md:p-8",
                ),
                class_name="grid gap-10 pb-20 pt-7 lg:grid-cols-[1.2fr_0.8fr] lg:gap-14 lg:py-20",
            ),
            rx.el.blockquote(
                "“Optimization is only useful when you can see what was kept, what changed, and what it actually cost.”",
                class_name="mb-24 border-l-2 border-[#75e0bb] pl-6 text-xl leading-9 font-medium text-[#c4d5d2] md:text-2xl",
            ),
            rx.el.section(
                section_title(
                    "THE PROBLEM",
                    "Agent context grows faster than its usefulness.",
                    "Repeated tool outputs accumulate across steps. Blind trimming risks removing the errors, constraints, and paths that the next step needs.",
                ),
                rx.el.div(
                    panel(
                        "Too much repetition",
                        "Identical observations can be re-sent at every step, expanding cumulative prompt tokens.",
                        "copy",
                    ),
                    panel(
                        "Too much risk",
                        "A shorter prompt is not a win if an agent must retrieve missing information or loses a critical constraint.",
                        "shield-alert",
                    ),
                    panel(
                        "Too little evidence",
                        "Savings claims need execution-derived counts and honest separation of local time from provider latency.",
                        "chart-no-axes-combined",
                    ),
                    class_name="grid gap-4 md:grid-cols-3",
                ),
                class_name="mb-24",
            ),
            rx.el.section(
                section_title(
                    "HOW IT WORKS",
                    "Conservative by design.",
                    "A deterministic path makes safe decisions first; optional analysis only runs when its estimated benefit clears a configured ROI gate.",
                ),
                rx.el.div(
                    panel(
                        "01 / Inspect",
                        "Redact sensitive strings, detect protected messages and score the opportunity for savings.",
                        "scan-search",
                    ),
                    panel(
                        "02 / Decide",
                        "KEEP instructions, errors, constraints and paths. DROP exact, unprotected duplicates; validate any analyzer suggestions.",
                        "git-branch",
                    ),
                    panel(
                        "03 / Measure",
                        "Execute baseline and Memora through the same local agent, tracking prompt tokens and reacquisitions step by step.",
                        "activity",
                    ),
                    class_name="grid gap-4 md:grid-cols-3",
                ),
                class_name="mb-24",
            ),
            rx.el.section(
                rx.el.div(
                    section_title(
                        "VALUE / WITH CAVEATS",
                        "A smaller prompt is only part of the story.",
                        "Memora exposes what the optimizer did, how much context was sent and whether lost information had to be reacquired. Non-savings stay visible.",
                    ),
                    rx.el.a(
                        "Inspect real benchmark runs",
                        rx.icon("arrow-right", class_name="h-4 w-4"),
                        href="/benchmarks",
                        class_name=SECONDARY,
                    ),
                    class_name="flex flex-col items-start justify-between gap-6 lg:flex-row lg:items-end",
                ),
                rx.el.div(
                    panel(
                        "Architecture",
                        "The Reflex interface calls the Python engine server-side. The separate FastAPI service exposes the same backend operations; persistence is optional.",
                        "layers-3",
                    ),
                    panel(
                        "Metric methodology",
                        "Prompt tokens are summed across local deterministic-agent steps. Local execution time is not LLM latency. Costs appear only with explicit pricing.",
                        "ruler",
                    ),
                    class_name="mt-8 grid gap-4 md:grid-cols-2",
                ),
                status_note(
                    "Two measurement modes.",
                    "Local runs use deterministic prompt estimates and an optional separate probe. Controlled Gemini runs execute both arms and report actual provider usage, analyzer overhead and failures; neither mode verifies answer quality.",
                ),
                class_name="mb-20 space-y-6",
            ),
            rx.el.div(
                rx.el.div(
                    eyebrow("TRY IT YOURSELF"),
                    rx.el.h2(
                        "Bring a task, or explore the local run.",
                        class_name="text-2xl font-semibold text-[#eaf5f1] md:text-3xl",
                    ),
                ),
                rx.el.div(
                    rx.el.a("Open demo", href="/demo", class_name=PRIMARY),
                    rx.el.a(
                        "Use your Gemini key",
                        href="/session",
                        class_name=SECONDARY,
                    ),
                    class_name="flex flex-wrap gap-3",
                ),
                class_name="flex flex-col items-start justify-between gap-6 rounded-xl border border-[#365057] bg-[#10191d] p-7 md:flex-row md:items-center md:p-10",
            ),
        )
    )


def architecture() -> rx.Component:
    return shell(
        rx.el.div(
            page_intro(
                "SYSTEM DESIGN / 01",
                "A pipeline that can say no.",
                "Memora makes conservative context decisions and measures the consequences. The analyzer is optional, never a prerequisite for the deterministic path.",
            ),
            rx.el.section(
                section_title(
                    "EXECUTION FLOW",
                    "From observations to an auditable run.",
                    "The baseline and Memora variants see the same debugging task. Local runs use ten deterministic steps; controlled Gemini runs use a selectable number of provider-backed steps.",
                ),
                rx.el.div(
                    panel(
                        "01 · Ingest + redact",
                        "Accept bounded context items. Detect secrets and strip sensitive strings from the context passed to analysis and recorded events.",
                        "file-input",
                    ),
                    panel(
                        "02 · Protect",
                        "System, developer and user content, constraints, errors and paths are protected. These are kept even when they look repetitive.",
                        "shield-check",
                    ),
                    panel(
                        "03 · ROI gate",
                        "An optional Gemini analyzer is bypassed unless estimated token opportunity exceeds both the savings floor and analyzer-cost ratio. Calls are budgeted.",
                        "git-compare-arrows",
                    ),
                    panel(
                        "04 · Decide",
                        "Exact duplicates among unprotected assistant/tool items may be dropped. Analyzer output must cover every ID and honor protection rules; otherwise keep all.",
                        "list-checks",
                    ),
                    panel(
                        "05 · Execute + recover",
                        "Both variants run the same task in the selected mode. Missing required references are reintroduced and counted as information reacquisitions.",
                        "rotate-ccw",
                    ),
                    panel(
                        "06 · Record",
                        "Decision events and numeric metrics are kept for inspection. Optional Supabase writes fall back to process-local storage when tables are unavailable.",
                        "database",
                    ),
                    class_name="grid gap-4 md:grid-cols-2 xl:grid-cols-3",
                ),
                class_name="mb-20",
            ),
            rx.el.section(
                section_title(
                    "SAFETY CONTRACT",
                    "Reversible, never silently destructive.",
                    "Events describe each non-KEEP action with the step, item and token delta. The local agent retains its source observations so missing references can be reintroduced.",
                ),
                rx.el.div(
                    panel(
                        "Protected means KEEP",
                        "Instructions, user requests, errors, explicit requirements and file paths are not discarded by the optimizer.",
                        "lock-keyhole",
                    ),
                    panel(
                        "Bad analysis means KEEP",
                        "Malformed, incomplete or unsafe analyzer decisions fall back to redacted keep-all. Provider failure cannot become an invented optimization.",
                        "shield-x",
                    ),
                    panel(
                        "Recovery is measured",
                        "Reacquisition count and reacquisition tokens are reported separately; token savings do not imply improved task quality.",
                        "history",
                    ),
                    class_name="grid gap-4 md:grid-cols-3",
                ),
                class_name="mb-20",
            ),
            rx.el.section(
                section_title(
                    "SERVICE BOUNDARIES",
                    "Separate paths; shared backend.",
                    "The Reflex UI invokes Python engine and provider functions on the server. FastAPI is a separate HTTP surface for session, chat, demo, benchmark and health APIs.",
                ),
                rx.el.div(
                    panel(
                        "Local engine",
                        "Deterministic local agent execution or controlled provider-backed arms, with optimizer decisions, step events and distinct timing boundaries.",
                        "cpu",
                    ),
                    panel(
                        "Gemini provider",
                        "BYOK sessions and controlled real-comparison modes make provider requests. Local demo probes remain separate from deterministic token estimates; failures are reported.",
                        "sparkles",
                    ),
                    panel(
                        "Optional persistence",
                        "Supabase is checked before writes. Without required tables, records remain process-local and disappear on restart; this is not production durability.",
                        "hard-drive",
                    ),
                    class_name="grid gap-4 md:grid-cols-3",
                ),
                status_note(
                    "Metric boundaries matter.",
                    "Local prompt estimates are not provider billing usage. Controlled Gemini runs report actual usage including analyzer overhead. Dollar estimates require configured prices; local execution is not API latency.",
                ),
                class_name="space-y-6",
            ),
            rx.el.div(
                rx.el.a("Run a demo", href="/demo", class_name=PRIMARY),
                rx.el.a(
                    "View benchmarks", href="/benchmarks", class_name=SECONDARY
                ),
                class_name="mt-12 flex flex-wrap gap-3",
            ),
        )
    )


def metric(label: str, value, help_text: str) -> rx.Component:
    return rx.el.div(
        rx.el.p(label, class_name="text-xs font-medium text-[#9cadb2]"),
        rx.el.p(
            value,
            class_name="mt-3 break-all font-mono text-2xl font-semibold text-[#eaf5f1]",
        ),
        rx.el.p(help_text, class_name="mt-2 text-xs text-[#81959b]"),
        class_name="rounded-xl border border-[#243238] bg-[#10191d] p-5",
    )


def demo_event(row: dict[str, str]) -> rx.Component:
    return rx.el.div(
        rx.el.span(
            f"STEP {row['step']}",
            class_name="shrink-0 font-mono text-xs text-[#75e0bb]",
        ),
        rx.el.span(
            row["kind"], class_name="shrink-0 font-mono text-xs text-[#f3bb6e]"
        ),
        rx.el.span(
            row["detail"],
            class_name="min-w-0 break-words text-sm text-[#b9c9c9]",
        ),
        class_name="flex flex-wrap gap-x-5 gap-y-2 border-b border-[#243238] py-3 last:border-b-0",
    )


def demo_llm_results() -> rx.Component:
    return rx.el.div(
        rx.el.div(
            eyebrow("MEASURED / GEMINI COMPARISON"),
            rx.el.h2(
                "Provider-reported usage",
                class_name="text-2xl font-semibold text-[#eaf5f1]",
            ),
            rx.el.p(
                f"Session {DemoState.session_id}",
                class_name="break-all font-mono text-xs text-[#81959b]",
            ),
        ),
        status_note(
            "Actual requests, not a quality score.", DemoState.status_note
        ),
        rx.el.p(
            f"Main · {DemoState.main_model}   /   Analyzer · {DemoState.analyzer_model}",
            class_name="mb-4 font-mono text-xs text-[#75e0bb]",
        ),
        rx.el.div(
            metric(
                "BASELINE · STATUS / STEPS",
                DemoState.baseline_status,
                f"Completed {DemoState.baseline_steps}",
            ),
            metric(
                "MEMORA · STATUS / STEPS",
                DemoState.memora_status,
                f"Completed {DemoState.memora_steps}",
            ),
            metric(
                "BASELINE · MAIN INPUT",
                DemoState.baseline_main_input,
                "Provider-reported tokens",
            ),
            metric(
                "BASELINE · MAIN OUTPUT",
                DemoState.baseline_main_output,
                "Includes thinking tokens when reported",
            ),
            metric(
                "MEMORA · MAIN INPUT",
                DemoState.memora_main_input,
                "Provider-reported tokens",
            ),
            metric(
                "MEMORA · MAIN OUTPUT",
                DemoState.memora_main_output,
                "Includes thinking tokens when reported",
            ),
            metric(
                "MEMORA · ANALYZER INPUT",
                DemoState.analyzer_input,
                f"Analyzer calls: {DemoState.analyzer_calls}",
            ),
            metric(
                "MEMORA · ANALYZER OUTPUT",
                DemoState.analyzer_output,
                "Includes thinking tokens when reported",
            ),
            class_name="grid grid-cols-2 gap-3 lg:grid-cols-4",
        ),
        rx.el.div(
            metric(
                "BASELINE · ACTUAL TOTAL",
                DemoState.baseline_total,
                "Main usage, including reported overhead",
            ),
            metric(
                "MEMORA · ACTUAL TOTAL",
                DemoState.memora_total,
                "Main + analyzer usage, including reported overhead",
            ),
            metric(
                "NET TOKENS SAVED",
                DemoState.net_saved,
                "Baseline total minus Memora total; negative means more tokens",
            ),
            metric(
                "ROI STATUS",
                DemoState.roi_note,
                "Per-step gate decisions in timeline",
            ),
            class_name="grid grid-cols-2 gap-3 lg:grid-cols-4",
        ),
        rx.el.div(
            metric(
                "BASELINE · MAIN LATENCY",
                DemoState.baseline_main_latency,
                "Measured provider call wall time",
            ),
            metric(
                "MEMORA · MAIN LATENCY",
                DemoState.memora_main_latency,
                "Measured provider call wall time",
            ),
            metric(
                "MEMORA · ANALYZER LATENCY",
                DemoState.analyzer_latency,
                "Measured analyzer request wall time",
            ),
            metric(
                "MEMORA · TOTAL WALL TIME",
                DemoState.memora_ms,
                "Optimization + main calls + local work",
            ),
            class_name="grid grid-cols-2 gap-3 lg:grid-cols-4",
        ),
        rx.el.div(
            metric(
                "BASELINE · ESTIMATED COST",
                DemoState.baseline_cost,
                "Only with configured prices",
            ),
            metric(
                "MEMORA · ESTIMATED COST",
                DemoState.memora_cost,
                "Main + analyzer, only with configured prices",
            ),
            metric(
                "MEMORA · MAIN COST", DemoState.main_cost, "Main model only"
            ),
            metric(
                "MEMORA · ANALYZER COST",
                DemoState.analyzer_cost,
                "Analyzer model only",
            ),
            metric("KEEP", DemoState.keep_count, "Validated context decisions"),
            metric(
                "COMPRESS / DROP",
                f"{DemoState.compress_count} / {DemoState.drop_count}",
                "Validated context decisions",
            ),
            class_name="grid grid-cols-2 gap-3 lg:grid-cols-4",
        ),
        rx.cond(
            DemoState.savings_warning,
            status_note(
                "No net token savings.",
                "Memora's actual total, including analyzer overhead, is not below baseline.",
            ),
            rx.el.div(),
        ),
        rx.el.div(
            rx.el.h3(
                "Optimization, decisions + execution timeline",
                class_name="mb-4 font-semibold text-[#eaf5f1]",
            ),
            rx.cond(
                DemoState.events.length() > 0,
                rx.foreach(DemoState.events, demo_event),
                rx.el.p(
                    "No events recorded.", class_name="text-sm text-[#9cadb2]"
                ),
            ),
            class_name="rounded-xl border border-[#243238] bg-[#10191d] p-5",
        ),
        rx.el.p(
            f"Persistence: {DemoState.persistence}. Unavailable tables use process-local records only.",
            class_name="text-xs text-[#f3bb6e]",
        ),
        class_name="space-y-5",
    )


def demo_results() -> rx.Component:
    return rx.el.div(
        rx.el.div(
            rx.el.div(
                eyebrow("MEASURED / LOCAL SIMULATION"),
                rx.el.h2(
                    "Run comparison",
                    class_name="text-2xl font-semibold text-[#eaf5f1]",
                ),
            ),
            rx.el.span(
                f"Session {DemoState.session_id}",
                class_name="max-w-full break-all font-mono text-xs text-[#81959b]",
            ),
            class_name="flex flex-col justify-between gap-3 sm:flex-row sm:items-end",
        ),
        rx.cond(
            DemoState.savings_warning,
            status_note(
                "No token savings in this run.",
                "The optimized variant did not use fewer prompt tokens than baseline.",
            ),
            rx.el.div(),
        ),
        rx.el.div(
            metric(
                "BASELINE · PROMPT TOKENS",
                DemoState.baseline_tokens,
                "Cumulative across ten local steps",
            ),
            metric(
                "MEMORA · PROMPT TOKENS",
                DemoState.memora_tokens,
                "Cumulative across ten local steps",
            ),
            metric(
                "BASELINE · LOCAL EXECUTION",
                DemoState.baseline_ms,
                "Not model latency",
            ),
            metric(
                "MEMORA · LOCAL EXECUTION",
                DemoState.memora_ms,
                "Not model latency",
            ),
            class_name="grid grid-cols-2 gap-3 lg:grid-cols-4",
        ),
        rx.el.div(
            metric(
                "BASELINE · REACQUISITIONS",
                DemoState.baseline_reacquisitions,
                f"Recovered tokens: {DemoState.baseline_reacquisition_tokens}",
            ),
            metric(
                "MEMORA · REACQUISITIONS",
                DemoState.memora_reacquisitions,
                f"Recovered tokens: {DemoState.memora_reacquisition_tokens}",
            ),
            metric(
                "NON-KEEP DECISIONS",
                DemoState.decision_count,
                "Memora decisions recorded",
            ),
            metric(
                "PROVIDER STATUS",
                DemoState.provider_status,
                "Optional, separate Gemini probe",
            ),
            class_name="grid grid-cols-2 gap-3 lg:grid-cols-4",
        ),
        rx.el.div(
            metric(
                "BASELINE · ESTIMATED COST",
                DemoState.baseline_cost,
                "Requires configured prices",
            ),
            metric(
                "MEMORA · ESTIMATED COST",
                DemoState.memora_cost,
                "Requires configured prices",
            ),
            class_name="grid gap-3 sm:grid-cols-2",
        ),
        rx.el.div(
            rx.el.h3(
                "Provider probe", class_name="font-semibold text-[#eaf5f1]"
            ),
            rx.el.p(
                DemoState.probe_detail, class_name="mt-2 text-sm text-[#9cadb2]"
            ),
            rx.el.p(
                f"Probe main · {DemoState.main_model}   /   Analyzer · {DemoState.analyzer_model}",
                class_name="mt-2 font-mono text-xs text-[#75e0bb]",
            ),
            rx.el.p(
                f"Persistence: {DemoState.persistence}. Unavailable tables use process-local records only.",
                class_name="mt-2 text-xs text-[#f3bb6e]",
            ),
            class_name="rounded-xl border border-[#243238] bg-[#10191d] p-5",
        ),
        rx.el.div(
            rx.el.h3(
                "Decision + recovery timeline",
                class_name="mb-4 font-semibold text-[#eaf5f1]",
            ),
            rx.cond(
                DemoState.events.length() > 0,
                rx.foreach(DemoState.events, demo_event),
                rx.el.p(
                    "No non-KEEP decisions or reacquisitions in this run.",
                    class_name="text-sm text-[#9cadb2]",
                ),
            ),
            class_name="rounded-xl border border-[#243238] bg-[#10191d] p-5",
        ),
        class_name="space-y-5",
    )


def demo_mode_button(mode: str, title: str) -> rx.Component:
    return rx.el.button(
        title,
        type="button",
        on_click=lambda: DemoState.choose_mode(mode),
        disabled=DemoState.running,
        class_name=rx.cond(
            DemoState.mode == mode,
            "rounded-lg border border-[#75e0bb] bg-[#75e0bb]/10 px-4 py-2.5 text-left text-sm font-medium text-[#75e0bb] disabled:opacity-50",
            "rounded-lg border border-[#365057] bg-[#0a0f12] px-4 py-2.5 text-left text-sm font-medium text-[#afc0c2] hover:border-[#75e0bb] disabled:opacity-50",
        ),
    )


def demo_step_button(count: int) -> rx.Component:
    return rx.el.button(
        f"{count} steps",
        type="button",
        on_click=lambda: DemoState.choose_steps(count),
        disabled=DemoState.running,
        class_name=rx.cond(
            DemoState.steps == count,
            "rounded-lg border border-[#75e0bb] bg-[#75e0bb]/10 px-4 py-2 font-mono text-xs text-[#75e0bb] disabled:opacity-50",
            "rounded-lg border border-[#365057] bg-[#0a0f12] px-4 py-2 font-mono text-xs text-[#afc0c2] hover:border-[#75e0bb] disabled:opacity-50",
        ),
    )


def task_button(task_id: str, title: str) -> rx.Component:
    return rx.el.button(
        title,
        type="button",
        on_click=lambda: DemoState.choose_task(task_id),
        disabled=DemoState.running,
        class_name=rx.cond(
            DemoState.task_id == task_id,
            "rounded-lg border border-[#75e0bb] bg-[#75e0bb]/10 px-4 py-2.5 text-left text-sm font-medium text-[#75e0bb] disabled:opacity-50",
            "rounded-lg border border-[#365057] bg-[#10191d] px-4 py-2.5 text-left text-sm font-medium text-[#afc0c2] hover:border-[#75e0bb] disabled:opacity-50",
        ),
    )


def demo() -> rx.Component:
    return shell(
        rx.el.div(
            page_intro(
                "INTERACTIVE / 02",
                "Watch context decisions happen.",
                "Compare baseline and Memora on the same debugging task. Choose a ten-step local simulation or a controlled real Gemini comparison; measurements are computed on demand.",
            ),
            rx.el.div(
                rx.el.div(
                    rx.el.h2(
                        "Choose an investigation",
                        class_name="text-lg font-semibold text-[#eaf5f1]",
                    ),
                    rx.el.p(
                        "Both variants investigate the same task with separate execution paths.",
                        class_name="mt-2 text-sm text-[#9cadb2]",
                    ),
                    rx.el.div(
                        demo_mode_button(
                            "deterministic", "Deterministic · ten-step local"
                        ),
                        demo_mode_button(
                            "llm", "Real Gemini · controlled comparison"
                        ),
                        class_name="mt-5 flex flex-wrap gap-2",
                    ),
                    rx.cond(
                        DemoState.mode == "llm",
                        rx.el.div(
                            rx.el.p(
                                "Steps per arm · default 3",
                                class_name="mt-5 text-sm text-[#b6c5c7]",
                            ),
                            rx.el.div(
                                demo_step_button(1),
                                demo_step_button(3),
                                demo_step_button(5),
                                demo_step_button(10),
                                class_name="mt-2 flex flex-wrap gap-2",
                            ),
                            status_note(
                                "Real calls and possible charges.",
                                "Both arms send a Gemini request per step; eligible optimizer steps may call the analyzer. Provider failures are shown explicitly; this does not validate answer quality.",
                            ),
                        ),
                        rx.el.p(
                            "Local agent: ten observation steps per variant. Prompt counts are estimates.",
                            class_name="mt-4 text-xs text-[#9cadb2]",
                        ),
                    ),
                    rx.el.div(
                        task_button(
                            "null-config-crash", "Missing configuration"
                        ),
                        task_button("auth-redirect-loop", "Auth redirect loop"),
                        task_button("database-deadlock", "Database deadlock"),
                        task_button("cache-staleness", "Stale inventory cache"),
                        class_name="mt-5 grid gap-2 sm:grid-cols-2",
                    ),
                    rx.cond(
                        DemoState.mode == "deterministic",
                        rx.el.div(
                            rx.el.button(
                                rx.icon("radio", class_name="h-4 w-4"),
                                rx.cond(
                                    DemoState.probe,
                                    "Gemini probe enabled",
                                    "Gemini probe disabled",
                                ),
                                type="button",
                                on_click=DemoState.toggle_probe,
                                disabled=DemoState.running,
                                class_name=rx.cond(
                                    DemoState.probe,
                                    "mt-5 flex items-center gap-2 rounded-lg border border-[#75e0bb] bg-[#75e0bb]/10 px-4 py-2.5 text-sm text-[#75e0bb] disabled:opacity-50",
                                    "mt-5 flex items-center gap-2 rounded-lg border border-[#365057] px-4 py-2.5 text-sm text-[#9cadb2] hover:text-[#eaf5f1] disabled:opacity-50",
                                ),
                            ),
                            rx.el.p(
                                "Optional: one separate provider hypothesis probe. It does not affect local token comparisons.",
                                class_name="mt-3 text-xs leading-6 text-[#81959b]",
                            ),
                        ),
                        rx.el.div(),
                    ),
                    rx.cond(
                        DemoState.mode == "llm",
                        rx.el.p(
                            DemoState.configured_model_roles,
                            class_name="mt-5 break-words font-mono text-xs text-[#75e0bb]",
                        ),
                        rx.el.div(),
                    ),
                    rx.el.button(
                        rx.icon("play", class_name="h-4 w-4"),
                        rx.cond(
                            DemoState.running, "Running comparison…", "Run demo"
                        ),
                        on_click=DemoState.run_demo,
                        disabled=DemoState.running,
                        class_name="mt-6 inline-flex items-center justify-center gap-2 rounded-lg bg-[#75e0bb] px-5 py-3 text-sm font-semibold text-[#0a0f12] hover:bg-[#a2f2d5] disabled:cursor-not-allowed disabled:opacity-50",
                    ),
                    class_name="rounded-xl border border-[#243238] bg-[#10191d] p-6",
                ),
                rx.el.div(
                    eyebrow("READ THIS FIRST"),
                    rx.el.h3(
                        "What this run proves",
                        class_name="text-xl font-semibold text-[#eaf5f1]",
                    ),
                    rx.el.p(
                        rx.cond(
                            DemoState.mode == "llm",
                            "Gemini mode executes both arms and reports provider usage, analyzer overhead and failures. Context decisions are conservative; no answer quality is scored.",
                            "Local mode measures prompt estimates and reacquisition inside a deterministic simulation, not Gemini inference or answer quality.",
                        ),
                        class_name="mt-4 text-sm leading-7 text-[#9cadb2]",
                    ),
                    status_note(
                        "Storage availability",
                        "Missing Supabase tables do not block this demo. Event and metric records remain in the running process and are lost on restart.",
                    ),
                    class_name="space-y-5 rounded-xl border border-[#243238] bg-[#10191d] p-6",
                ),
                class_name="mb-10 grid gap-5 lg:grid-cols-2",
            ),
            rx.cond(
                DemoState.running,
                rx.el.div(
                    rx.icon(
                        "loader-circle",
                        class_name="h-5 w-5 animate-spin text-[#75e0bb]",
                    ),
                    rx.cond(
                        DemoState.mode == "llm",
                        "Calling Gemini for both arms and recording actual usage…",
                        "Running local agent and recording events…",
                    ),
                    class_name="mb-6 flex items-center gap-3 rounded-xl border border-[#365057] bg-[#10191d] p-5 text-sm text-[#c4d5d2]",
                ),
                rx.el.div(),
            ),
            rx.cond(
                DemoState.error != "",
                status_note("Run unavailable.", DemoState.error),
                rx.el.div(),
            ),
            rx.cond(
                DemoState.has_result,
                rx.cond(
                    DemoState.result_mode == "llm",
                    demo_llm_results(),
                    demo_results(),
                ),
                rx.el.div(
                    "No run yet. Choose a task and run the demo to see measured results.",
                    class_name="rounded-xl border border-dashed border-[#365057] p-10 text-center text-sm text-[#9cadb2]",
                ),
            ),
        )
    )


def session_decision(row: dict[str, str]) -> rx.Component:
    return rx.el.div(
        rx.el.span(
            row["action"],
            class_name="font-mono text-xs font-semibold text-[#75e0bb]",
        ),
        rx.el.span(row["reason"], class_name="text-sm text-[#b6c5c7]"),
        rx.el.span(
            f"{row['tokens']} tokens",
            class_name="font-mono text-xs text-[#81959b]",
        ),
        class_name="flex flex-wrap items-center gap-4 border-b border-[#243238] py-3 last:border-0",
    )


def session_results() -> rx.Component:
    return rx.el.div(
        section_title(
            "REAL PROVIDER RESPONSE",
            "Result and context accounting.",
            "The answer comes from the submitted Gemini request. Optimization before/after counts are separate from provider-reported usage.",
        ),
        rx.el.div(
            rx.el.p(
                f"Main / {SessionState.model}",
                class_name="font-mono text-xs text-[#75e0bb]",
            ),
            rx.el.p(
                SessionState.answer,
                class_name="mt-5 whitespace-pre-wrap break-words text-sm leading-7 text-[#d5e4e1]",
            ),
            class_name="rounded-xl border border-[#365057] bg-[#10191d] p-6",
        ),
        rx.el.div(
            metric(
                "CONTEXT · BEFORE",
                SessionState.before_tokens,
                "Optimizer tokens",
            ),
            metric(
                "CONTEXT · AFTER", SessionState.after_tokens, "Optimizer tokens"
            ),
            metric(
                "PROVIDER INPUT",
                SessionState.input_tokens,
                "Gemini-reported usage",
            ),
            metric(
                "PROVIDER OUTPUT",
                SessionState.output_tokens,
                "Gemini-reported usage",
            ),
            class_name="grid grid-cols-2 gap-3 lg:grid-cols-4",
        ),
        rx.el.div(
            metric(
                "OPTIMIZATION",
                SessionState.optimization_status,
                f"Analyzer calls: {SessionState.analyzer_calls}",
            ),
            metric(
                "REQUEST WALL TIME",
                SessionState.elapsed,
                "Optimization + provider request",
            ),
            metric(
                "ESTIMATED COST",
                SessionState.estimated_cost,
                "Only with configured prices",
            ),
            class_name="grid gap-3 sm:grid-cols-3",
        ),
        rx.el.div(
            rx.el.h3(
                "Context decisions",
                class_name="mb-2 font-semibold text-[#eaf5f1]",
            ),
            rx.foreach(SessionState.decisions, session_decision),
            class_name="rounded-xl border border-[#243238] bg-[#10191d] p-5",
        ),
        class_name="space-y-5",
    )


def session() -> rx.Component:
    return shell(
        rx.el.div(
            page_intro(
                "BRING YOUR OWN KEY / 03",
                "A real request. Your context.",
                "Submit a task to Gemini through Memora's server-side provider and optimizer. A key is passed only as a transient form event argument, never kept in Reflex state.",
            ),
            rx.el.div(
                rx.el.form(
                    rx.el.div(
                        rx.icon(
                            "sparkles", class_name="h-5 w-5 text-[#75e0bb]"
                        ),
                        rx.el.div(
                            rx.el.p(
                                "Provider / Gemini",
                                class_name="font-semibold text-[#eaf5f1]",
                            ),
                            rx.el.p(
                                f"Main model: {SessionState.model}",
                                class_name="font-mono text-xs text-[#9cadb2]",
                            ),
                        ),
                        class_name="flex items-center gap-3 rounded-lg border border-[#365057] bg-[#0a0f12] p-4",
                    ),
                    rx.el.div(
                        rx.el.label(
                            "Task prompt",
                            html_for="task",
                            class_name="mb-2 block text-sm font-semibold text-[#eaf5f1]",
                        ),
                        rx.el.textarea(
                            id="task",
                            name="task",
                            required=True,
                            max_length=12000,
                            placeholder="Describe the problem or task you want help with…",
                            class_name="min-h-40 w-full resize-y rounded-lg border border-[#365057] bg-[#0a0f12] p-4 text-sm text-[#eaf5f1] placeholder:text-[#81959b] focus:border-[#75e0bb] focus:outline-none",
                        ),
                        class_name="mt-6",
                    ),
                    rx.el.div(
                        rx.el.label(
                            "Gemini API key",
                            html_for="api_key",
                            class_name="mb-2 block text-sm font-semibold text-[#eaf5f1]",
                        ),
                        rx.el.input(
                            id="api_key",
                            name="api_key",
                            type="password",
                            required=True,
                            auto_complete="off",
                            placeholder="Enter your key for this request",
                            class_name="w-full rounded-lg border border-[#365057] bg-[#0a0f12] px-4 py-3 text-sm text-[#eaf5f1] placeholder:text-[#81959b] focus:border-[#75e0bb] focus:outline-none",
                        ),
                        rx.el.p(
                            "Submitted for this request only. Do not enter a key you do not control.",
                            class_name="mt-2 text-xs text-[#9cadb2]",
                        ),
                        class_name="mt-5",
                    ),
                    rx.el.button(
                        rx.icon("send", class_name="h-4 w-4"),
                        rx.cond(
                            SessionState.running,
                            "Waiting for Gemini…",
                            "Send to Gemini",
                        ),
                        type="submit",
                        disabled=SessionState.running,
                        class_name="mt-6 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-[#75e0bb] px-5 py-3 text-sm font-semibold text-[#0a0f12] hover:bg-[#a2f2d5] disabled:cursor-not-allowed disabled:opacity-50",
                    ),
                    on_submit=SessionState.submit_session,
                    reset_on_submit=True,
                    class_name="rounded-xl border border-[#243238] bg-[#10191d] p-6",
                ),
                rx.el.div(
                    eyebrow("REQUEST BOUNDARY"),
                    rx.el.h2(
                        "What happens to your input",
                        class_name="text-xl font-semibold text-[#eaf5f1]",
                    ),
                    rx.el.div(
                        panel(
                            "Safe context",
                            "The optimizer protects user instructions and conservatively keeps task context. With only one user item, no reduction is expected.",
                            "shield-check",
                        ),
                        panel(
                            "Provider call",
                            "The submitted key is used for this request. Gemini may return a real answer, or a categorized failure if unavailable.",
                            "arrow-up-right",
                        ),
                        class_name="mt-5 grid gap-4",
                    ),
                    status_note(
                        "No invented answer.",
                        "If the provider times out or rejects the request, the interface shows an unavailable status rather than simulated content.",
                    ),
                    class_name="space-y-5",
                ),
                class_name="mb-10 grid gap-8 lg:grid-cols-[1.1fr_0.9fr]",
            ),
            rx.cond(
                SessionState.running,
                rx.el.div(
                    rx.icon(
                        "loader-circle",
                        class_name="h-5 w-5 animate-spin text-[#75e0bb]",
                    ),
                    "Optimizing context and waiting for provider…",
                    class_name="mb-6 flex items-center gap-3 rounded-xl border border-[#365057] p-5 text-sm text-[#c4d5d2]",
                ),
                rx.el.div(),
            ),
            rx.cond(
                SessionState.error != "",
                status_note("Request unavailable.", SessionState.error),
                rx.el.div(),
            ),
            rx.cond(
                SessionState.has_result,
                session_results(),
                rx.el.div(
                    "No request yet. Submit a task and key to see the actual provider result and usage.",
                    class_name="rounded-xl border border-dashed border-[#365057] p-10 text-center text-sm text-[#9cadb2]",
                ),
            ),
        )
    )


def benchmark_mode_button(mode: str, title: str) -> rx.Component:
    return rx.el.button(
        title,
        type="button",
        on_click=lambda: BenchmarkState.choose_mode(mode),
        disabled=BenchmarkState.running,
        class_name=rx.cond(
            BenchmarkState.mode == mode,
            "rounded-lg border border-[#75e0bb] bg-[#75e0bb]/10 px-4 py-2.5 text-left text-sm font-medium text-[#75e0bb] disabled:opacity-50",
            "rounded-lg border border-[#365057] bg-[#0a0f12] px-4 py-2.5 text-left text-sm font-medium text-[#afc0c2] hover:border-[#75e0bb] disabled:opacity-50",
        ),
    )


def repeat_button(count: int) -> rx.Component:
    return rx.el.button(
        f"{count} repeats",
        type="button",
        on_click=lambda: BenchmarkState.choose_repeats(count),
        disabled=BenchmarkState.running,
        class_name=rx.cond(
            BenchmarkState.repeats == count,
            "rounded-lg border border-[#75e0bb] bg-[#75e0bb]/10 px-4 py-2.5 font-mono text-sm text-[#75e0bb] disabled:opacity-50",
            "rounded-lg border border-[#365057] bg-[#0a0f12] px-4 py-2.5 font-mono text-sm text-[#afc0c2] hover:border-[#75e0bb] disabled:opacity-50",
        ),
    )


def benchmark_row(row: dict[str, str | bool]) -> rx.Component:
    return rx.el.div(
        rx.el.div(
            rx.el.h3(
                row["task"].to(str),
                class_name="text-base font-semibold text-[#eaf5f1]",
            ),
            rx.cond(
                row["failed"].to(bool),
                rx.el.span(
                    "INCOMPLETE · PROVIDER FAILURE",
                    class_name="w-fit rounded bg-[#f3bb6e]/10 px-2 py-1 font-mono text-xs text-[#f3bb6e]",
                ),
                rx.cond(
                    row["warning"].to(bool),
                    rx.el.span(
                        "NO SAVINGS",
                        class_name="w-fit rounded bg-[#f3bb6e]/10 px-2 py-1 font-mono text-xs text-[#f3bb6e]",
                    ),
                    rx.el.span(
                        "FEWER TOKENS",
                        class_name="w-fit rounded bg-[#75e0bb]/10 px-2 py-1 font-mono text-xs text-[#75e0bb]",
                    ),
                ),
            ),
            class_name="flex flex-wrap items-center gap-3",
        ),
        rx.el.div(
            rx.el.div(
                rx.el.p("BASELINE", class_name="text-xs text-[#9cadb2]"),
                rx.el.p(
                    row["baseline"].to(str),
                    class_name="mt-1 font-mono text-xl text-[#eaf5f1]",
                ),
                rx.el.p(
                    row["baseline_ms"].to(str),
                    class_name="mt-1 font-mono text-xs text-[#81959b]",
                ),
                class_name="rounded-lg border border-[#243238] bg-[#0a0f12] p-4",
            ),
            rx.el.div(
                rx.el.p("MEMORA", class_name="text-xs text-[#75e0bb]"),
                rx.el.p(
                    row["memora"].to(str),
                    class_name="mt-1 font-mono text-xl text-[#eaf5f1]",
                ),
                rx.el.p(
                    row["memora_ms"].to(str),
                    class_name="mt-1 font-mono text-xs text-[#81959b]",
                ),
                class_name="rounded-lg border border-[#365057] bg-[#0a0f12] p-4",
            ),
            class_name="mt-4 grid grid-cols-2 gap-3",
        ),
        rx.el.p(
            rx.cond(
                BenchmarkState.result_mode == "llm",
                "Mean actual total tokens (main + analyzer + reported overhead) · full wall time in ms",
                "Mean estimated cumulative prompt tokens · local execution ms (not model latency)",
            ),
            class_name="mt-3 text-xs text-[#81959b]",
        ),
        rx.cond(
            BenchmarkState.result_mode == "llm",
            rx.el.div(
                rx.el.p(
                    row["details"].to(str),
                    class_name="mt-3 break-words font-mono text-xs leading-6 text-[#b6c5c7]",
                ),
                rx.cond(
                    row["failed"].to(bool),
                    rx.el.p(
                        row["failure_details"].to(str),
                        class_name="mt-3 break-words text-xs leading-6 text-[#f3bb6e]",
                    ),
                    rx.el.div(),
                ),
            ),
            rx.el.div(),
        ),
        class_name="rounded-xl border border-[#243238] bg-[#10191d] p-5",
    )


def benchmarks() -> rx.Component:
    return shell(
        rx.el.div(
            page_intro(
                "MEASUREMENT LAB / 04",
                "Run the comparison yourself.",
                "Eight debugging investigations, repeated on demand. Choose a local deterministic run or a controlled real Gemini comparison; no benchmark numbers are baked into this page.",
            ),
            rx.el.div(
                rx.el.div(
                    rx.el.h2(
                        "Configure run",
                        class_name="text-lg font-semibold text-[#eaf5f1]",
                    ),
                    rx.el.p(
                        "Choose an execution mode.",
                        class_name="mt-2 text-sm text-[#9cadb2]",
                    ),
                    rx.el.div(
                        benchmark_mode_button(
                            "deterministic", "Deterministic · local"
                        ),
                        benchmark_mode_button(
                            "llm", "Real Gemini · controlled"
                        ),
                        class_name="mt-5 flex flex-wrap gap-2",
                    ),
                    rx.cond(
                        BenchmarkState.mode == "deterministic",
                        rx.el.div(
                            rx.el.p(
                                "Repeats per task",
                                class_name="mt-5 text-sm text-[#b6c5c7]",
                            ),
                            rx.el.div(
                                repeat_button(3),
                                repeat_button(4),
                                repeat_button(5),
                                class_name="mt-2 flex flex-wrap gap-2",
                            ),
                        ),
                        rx.el.div(
                            rx.el.p(
                                "3 repeats · 3 steps per arm",
                                class_name="mt-5 font-mono text-sm text-[#b6c5c7]",
                            ),
                            status_note(
                                "Real calls and possible charges.",
                                "Up to 8 tasks × 3 repeats × 2 arms × 3 steps = 144 main Gemini requests, plus eligible analyzer calls. This can take several minutes; partial failures are shown, not silently counted as wins.",
                            ),
                        ),
                    ),
                    rx.cond(
                        BenchmarkState.mode == "llm",
                        rx.el.p(
                            BenchmarkState.configured_model_roles,
                            class_name="mt-5 break-words font-mono text-xs text-[#75e0bb]",
                        ),
                        rx.el.div(),
                    ),
                    rx.el.button(
                        rx.icon("play", class_name="h-4 w-4"),
                        rx.cond(
                            BenchmarkState.running,
                            "Running all tasks…",
                            "Run benchmarks",
                        ),
                        on_click=BenchmarkState.run_benchmarks,
                        disabled=BenchmarkState.running,
                        class_name="mt-6 inline-flex items-center justify-center gap-2 rounded-lg bg-[#75e0bb] px-5 py-3 text-sm font-semibold text-[#0a0f12] hover:bg-[#a2f2d5] disabled:cursor-not-allowed disabled:opacity-50",
                    ),
                    class_name="rounded-xl border border-[#243238] bg-[#10191d] p-6",
                ),
                rx.el.div(
                    eyebrow("METHODOLOGY"),
                    rx.el.p(
                        rx.cond(
                            BenchmarkState.mode == "llm",
                            "Both arms run independent Gemini requests for the same task. Task averages include actual provider token totals and analyzer overhead; failed runs remain visible.",
                            "Each repeat runs baseline and optimized versions of the ten-step local sequence. Cards show mean estimated prompt tokens and local execution time.",
                        ),
                        class_name="text-sm leading-7 text-[#b6c5c7]",
                    ),
                    rx.el.p(
                        rx.cond(
                            BenchmarkState.mode == "llm",
                            "Provider usage is not a quality score. Costs require configured pricing. Total wall time includes optimization and provider calls.",
                            "No provider calls are made here. Token totals are local estimates, not a provider bill; local runtime is not Gemini latency.",
                        ),
                        class_name="mt-4 text-sm leading-7 text-[#b6c5c7]",
                    ),
                    class_name="rounded-xl border border-[#243238] bg-[#10191d] p-6",
                ),
                class_name="mb-8 grid gap-5 lg:grid-cols-2",
            ),
            rx.cond(
                BenchmarkState.running,
                rx.el.div(
                    rx.icon(
                        "loader-circle",
                        class_name="h-5 w-5 animate-spin text-[#75e0bb]",
                    ),
                    BenchmarkState.status_note,
                    class_name="mb-6 flex items-center gap-3 rounded-xl border border-[#365057] p-5 text-sm text-[#c4d5d2]",
                ),
                rx.el.div(),
            ),
            rx.cond(
                BenchmarkState.error != "",
                status_note("Run unavailable.", BenchmarkState.error),
                rx.el.div(),
            ),
            rx.cond(
                BenchmarkState.has_result,
                rx.el.div(
                    rx.el.div(
                        rx.el.div(
                            eyebrow("EXECUTION-DERIVED RESULTS"),
                            rx.el.h2(
                                f"{BenchmarkState.task_count} tasks · {BenchmarkState.result_repeats} repeats each",
                                class_name="text-2xl font-semibold text-[#eaf5f1]",
                            ),
                        ),
                        rx.el.p(
                            f"Persistence: {BenchmarkState.persistence}",
                            class_name="font-mono text-xs text-[#f3bb6e]",
                        ),
                        class_name="flex flex-col justify-between gap-3 sm:flex-row sm:items-end",
                    ),
                    status_note(
                        "Measurement boundary.", BenchmarkState.status_note
                    ),
                    rx.el.p(
                        f"Main · {BenchmarkState.main_model}   /   Analyzer · {BenchmarkState.analyzer_model}",
                        class_name="mb-4 font-mono text-xs text-[#75e0bb]",
                    ),
                    rx.cond(
                        BenchmarkState.result_mode == "llm",
                        rx.el.p(
                            BenchmarkState.failures,
                            class_name="font-mono text-sm text-[#f3bb6e]",
                        ),
                        rx.el.div(),
                    ),
                    rx.cond(
                        BenchmarkState.warning,
                        status_note(
                            "Not every task saved tokens.",
                            "Compare the per-task results; the optimized path is not guaranteed to improve every run.",
                        ),
                        rx.el.div(),
                    ),
                    rx.el.div(
                        rx.foreach(BenchmarkState.results, benchmark_row),
                        class_name="grid gap-4 md:grid-cols-2",
                    ),
                    rx.cond(
                        BenchmarkState.result_mode == "llm",
                        status_note(
                            "Actual provider comparison.",
                            "Means include failed attempts' partial usage, if any. Main and analyzer usage are shown separately; no answer correctness is scored.",
                        ),
                        status_note(
                            "Local simulation only.",
                            "Runtime measures deterministic local execution, not provider latency. No answer quality is measured here.",
                        ),
                    ),
                    class_name="space-y-6",
                ),
                rx.el.div(
                    rx.icon(
                        "chart-no-axes-combined",
                        class_name="mx-auto mb-4 h-8 w-8 text-[#75e0bb]",
                    ),
                    rx.el.h2(
                        "No results yet",
                        class_name="text-lg font-semibold text-[#eaf5f1]",
                    ),
                    rx.el.p(
                        "Run the benchmark to populate per-task comparisons.",
                        class_name="mt-2 text-sm text-[#9cadb2]",
                    ),
                    class_name="rounded-xl border border-dashed border-[#365057] p-12 text-center",
                ),
            ),
        )
    )


app = rx.App(
    theme=rx.theme(appearance="light"),
    head_components=[
        rx.el.link(rel="preconnect", href="https://fonts.googleapis.com"),
        rx.el.link(
            rel="preconnect", href="https://fonts.gstatic.com", cross_origin=""
        ),
        rx.el.link(
            href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap",
            rel="stylesheet",
        ),
    ],
)
app.add_page(index, route="/", title="Memora | Context you can inspect")
app.add_page(architecture, route="/architecture", title="Architecture | Memora")
app.add_page(demo, route="/demo", title="Live demo | Memora")
app.add_page(session, route="/session", title="BYOK session | Memora")
app.add_page(benchmarks, route="/benchmarks", title="Benchmarks | Memora")
