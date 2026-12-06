
# Vexel

**Adaptive Context Compression & Token Optimization Engine for Long-Running AI Sessions**

[![PyPI version](https://img.shields.io/pypi/v/vexel-cli?color=blue&label=PyPI)](https://pypi.org/project/vexel-cli/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Live App](https://img.shields.io/badge/web-vexel--psi.vercel.app-black)](https://vexel-psi.vercel.app)

Vexel prevents context window bloat and accuracy degradation in extended LLM conversations and coding-agent workflows. Instead of blindly truncating message history or paying full token costs on repetitive turns, Vexel scores every context unit and applies a three-way **Keep / Compress / Drop** decision tree in real time.

* **Live Web Workspace:** [https://vexel-psi.vercel.app](https://vexel-psi.vercel.app)
* **Interactive Sandbox:** [https://vexel-psi.vercel.app/demo](https://vexel-psi.vercel.app/demo)
* **Bring Your Own Key (BYOK):** [https://vexel-psi.vercel.app/byok](https://vexel-psi.vercel.app/byok)
* **PyPI Package:** [https://pypi.org/project/vexel-cli](https://pypi.org/project/vexel-cli/)

---

## Core Capabilities

* **3-Way Context Triage (`Keep` / `Compress` / `Drop`):**
  * **Keep:** Preserves high-signal instructions, active constraints, recent turns, and critical code/state verbatim.
  * **Compress:** Condenses verbose tool outputs, stack traces, and historical reasoning into compact structured summaries.
  * **Drop:** Eliminates duplicate file reads, stale boilerplate, and near-duplicate context using exact-match and **Structural-Anchor Signature Deduplication** (digit-masked signatures plus unmasked file:line frames, exception messages and code bodies, so different errors are never merged) and importance scoring.
* **ROI-Gated Execution:** Evaluates token savings against compression overhead before invoking analyzer models, ensuring compression only runs when net token reduction is positive.
* **Interactive Web Platform (`/`, `/demo`, `/byok`):**
  * **Interactive Sandbox (`/demo`):** Explore real-time context trees, inspect per-turn Keep/Compress/Drop decisions, and measure token savings without setup.
  * **Bring Your Own Key (`/byok`):** Test Vexel directly against your own LLM provider keys (OpenAI, Anthropic, Google Gemini, Groq, OpenRouter) with in-memory request handling—keys are never stored or logged.
* **Developer CLI (`vexel-cli`):** Drop-in terminal tooling that hooks into local coding agents and wraps prompts or repository context before sending them to an LLM.

---

## Quick Start: Vexel CLI

Install the CLI globally from PyPI using `uv` (recommended) or `pip`:

```bash
uv tool install vexel-cli            # core CLI, Python standard library only
uv tool install "vexel-cli[proxy]"   # adds `vexel proxy` (httpx, starlette, uvicorn)

```

*(Or with pip: `pip install vexel-cli` / `pip install "vexel-cli[proxy]"`)*

Verify the installation:

```bash
vexel --version

```

### CLI Commands

| Command | Description |
| --- | --- |
| `vexel install` | Configures Vexel hooks and context-pruning integration in your current project workspace. |
| `vexel prune` | Compresses and deduplicates files, logs, or pasted context from the terminal before feeding an LLM. |
| `vexel wrap` | Wraps an existing CLI command or prompt pipeline with automatic Vexel context optimization. |
| `vexel proxy --target <url>` | Local OpenAI-compatible proxy (needs the `[proxy]` extra): prunes `messages` with cache-aware pruning (default `--epoch-threshold 500`), forwards your `Authorization` header to OpenAI, OpenRouter, Groq or Ollama, and relays SSE streams untouched. |
| `vexel stats` | Displays cumulative tokens saved, compression ratios, and Keep/Compress/Drop breakdowns. |

### Basic CLI Usage

```bash
# Initialize Vexel in your repository
vexel install

# Prune verbose context or logs before sending to an agent
vexel prune path/to/context.txt

# Run a local pruning proxy in front of any OpenAI-compatible API,
# then point your client at http://127.0.0.1:4000/v1
vexel proxy --target https://api.openai.com/v1

# Inspect token savings across sessions
vexel stats

```

---

## Architecture Overview

```text
┌──────────────────────┐      ┌────────────────────────────────────────┐
│   Vexel CLI / Web    │─────▶│           FastAPI Backend              │
│  (Next.js / argparse)│      │  • Structural-Anchor Deduplication     │
└──────────────────────┘      │  • Keep / Compress / Drop Scorer       │
                              │  • ROI Gate & Telemetry Engine         │
                              └───────────────┬────────────────────────┘
                                              │
                         ┌────────────────────┴────────────────────┐
                         ▼                                         ▼
           ┌───────────────────────────┐             ┌───────────────────────────┐
           │   BYOK / Analyzer LLMs    │             │   Supabase Persistence    │
           │ (Gemini / OpenAI / Local) │             │  (Session Trees & Stats)  │
           └───────────────────────────┘             └───────────────────────────┘

```

* **Frontend (`frontend/`):** Next.js 16, React, TypeScript, and Tailwind CSS featuring an interactive context tree visualizer and live token telemetry.
* **Backend (`build_memora_context_management_system/`):** Python 3.11+, FastAPI, Uvicorn, structural-anchor signature deduplication, ROI-gated compression policies, and Supabase session storage.
* **CLI (`cli/`):** Lightweight Python CLI distributed on PyPI as `vexel-cli` with automated Trusted Publisher CI/CD via GitHub Actions. `vexel prune` and `vexel proxy` run the deterministic pipeline entirely locally (no backend calls): immutable prefix zone, epoch-gated compaction and structural-anchor deduplication.

---

## Benchmarks

Ten synthetic but realistic multi-turn debugging traces (repeated stack traces, verbose build/test output, file reads, tool-call pairs, early constraints recalled on the last turn) replayed as an agent loop through `vexel_cli.core.prune_messages` with `epoch_token_threshold=500`, fully offline. Tokens use Vexel's approximate counter on both sides; cost simulates provider prefix caching (75% discount on the unchanged prefix) so pruning that rewrites earlier turns pays for the cache it breaks. These are synthetic traces, not a measurement of your workload.

| Trace | Raw tokens | Vexel tokens | Reduction | Constraints kept | Cost raw | Cost Vexel | Cost saved |
|---|---:|---:|---:|---:|---:|---:|---:|
| payments-timeout | 12,570 | 6,914 | 45.0% | 3/3 | 41,251 | 31,458 | 23.7% |
| auth-token-expiry | 12,424 | 7,484 | 39.8% | 3/3 | 40,763 | 31,578 | 22.5% |
| inventory-cache | 12,949 | 7,301 | 43.6% | 3/3 | 42,702 | 31,964 | 25.1% |
| etl-null-config | 12,412 | 8,050 | 35.1% | 3/3 | 41,082 | 33,040 | 19.6% |
| search-ranking | 12,474 | 7,520 | 39.7% | 3/3 | 41,138 | 31,639 | 23.1% |
| billing-rounding | 12,655 | 7,571 | 40.2% | 3/3 | 41,690 | 32,040 | 23.1% |
| scheduler-deadlock | 12,735 | 7,135 | 44.0% | 3/3 | 41,358 | 30,908 | 25.3% |
| upload-validation | 12,659 | 7,005 | 44.7% | 3/3 | 41,828 | 31,052 | 25.8% |
| webhook-retries | 12,871 | 8,529 | 33.7% | 3/3 | 42,058 | 33,514 | 20.3% |
| migration-failure | 12,746 | 7,138 | 44.0% | 3/3 | 42,188 | 31,748 | 24.7% |
| **All 10 traces** | **126,495** | **74,647** | **41.0%** | **100.0%** | **416,058** | **318,941** | **23.3%** |

Prune latency over 200 requests (warm, ongoing conversations): median 0.254 ms, p95 1.243 ms.
Cost is in input-token equivalents with a 75% discount on the cached prefix (epoch_token_threshold=500, recency_tail=4).

Latency is machine-dependent and varies between runs. Reproduce (no API keys needed):

```bash
python benchmarks/run_benchmark.py
```

Traces live in `benchmarks/traces/` and are regenerated deterministically by `benchmarks/generate_traces.py`.

---

## Self-Hosting (Local Development)

### Prerequisites

* Python 3.11+
* Node.js 20+
* A [Supabase](https://supabase.com) project (for persistent session storage)

### 1. Clone the Repository

```bash
git clone [https://github.com/vihaanj4ck/vexel.git](https://github.com/vihaanj4ck/vexel.git)
cd vexel

```

### 2. Start the Backend API

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

```

Create a `.env` file in the project root:

```env
VEXEL_ENV=development
VEXEL_CORS_ORIGINS=http://localhost:3000
SUPABASE_URL=[https://your-project-id.supabase.co](https://your-project-id.supabase.co)
SUPABASE_SECRET_KEY=your_supabase_secret_key

```

Run the FastAPI server:

```bash
uvicorn build_memora_context_management_system.backend.api:api --host 0.0.0.0 --port 8000 --workers 1

```

### 3. Start the Frontend

```bash
cd frontend
npm install

```

Create `frontend/.env.local`:

```env
NEXT_PUBLIC_VEXEL_API_URL=http://localhost:8000

```

Run the Next.js development server:

```bash
npm run dev

```

Open [http://localhost:3000](http://localhost:3000) to access the local web workspace.

---

## Security & Privacy

* **Zero Key Persistence in BYOK:** API keys entered on `/byok` are transmitted strictly per-request over HTTPS to execute your prompt and are never written to databases, logs, or browser local storage.
* **Strict Origin Isolation:** Production API endpoints enforce explicit CORS allowlists via `VEXEL_CORS_ORIGINS`.

---

## License

MIT License — see [LICENSE](https://www.google.com/search?q=LICENSE) for details.

```

```
