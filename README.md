```markdown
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
  * **Drop:** Eliminates duplicate file reads, stale boilerplate, and near-duplicate context using MinHash Locality-Sensitive Hashing (LSH) and semantic scoring.
* **ROI-Gated Execution:** Evaluates token savings against compression overhead before invoking analyzer models, ensuring compression only runs when net token reduction is positive.
* **Interactive Web Platform (`/`, `/demo`, `/byok`):**
  * **Interactive Sandbox (`/demo`):** Explore real-time context trees, inspect per-turn Keep/Compress/Drop decisions, and measure token savings without setup.
  * **Bring Your Own Key (`/byok`):** Test Vexel directly against your own LLM provider keys (OpenAI, Anthropic, Google Gemini, Groq, OpenRouter) with in-memory request handling—keys are never stored or logged.
* **Developer CLI (`vexel-cli`):** Drop-in terminal tooling that hooks into local coding agents and wraps prompts or repository context before sending them to an LLM.

---

## Quick Start: Vexel CLI

Install the CLI globally from PyPI using `uv` (recommended) or `pip`:

```bash
uv tool install vexel-cli

```

*(Or with pip: `pip install vexel-cli`)*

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
| `vexel stats` | Displays cumulative tokens saved, compression ratios, and Keep/Compress/Drop breakdowns. |

### Basic CLI Usage

```bash
# Initialize Vexel in your repository
vexel install

# Prune verbose context or logs before sending to an agent
vexel prune path/to/context.txt

# Inspect token savings across sessions
vexel stats

```

---

## Architecture Overview

```text
┌──────────────────────┐      ┌────────────────────────────────────────┐
│   Vexel CLI / Web    │─────▶│           FastAPI Backend              │
│  (Next.js / Typer)   │      │  • MinHash LSH Deduplication           │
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
* **Backend (`build_memora_context_management_system/`):** Python 3.11+, FastAPI, Uvicorn, MinHash LSH deduplication, ROI-gated compression policies, and Supabase session storage.
* **CLI (`cli/`):** Lightweight Python CLI distributed on PyPI as `vexel-cli` with automated Trusted Publisher CI/CD via GitHub Actions.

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
