# Data Analyst Agent

A multi-step AI agent that answers questions about your CSV data. It plans, runs SQL,
fixes its own errors, draws charts, and asks for your approval before taking write-like actions.

**What makes it more than a chatbot**

| Feature | Where |
|---|---|
| Tool-calling loop (plan → act → observe → retry), 8-step cap | `app/agent.py` |
| Self-correction: SQL errors go back to the model as tool errors | `app/agent.py`, `app/tools.py` |
| Human-in-the-loop: `save_view` pauses until you click Approve/Deny | `app/agent.py`, `static/index.html` |
| Guardrails: SELECT-only validator **plus** DuckDB with external access disabled, 10 s timeout, 200-row cap | `app/sql_guard.py`, `app/tools.py` |
| Live streaming of every agent step to the UI (SSE) | `app/main.py` |
| Provider-agnostic `LLM` interface + scripted fake for deterministic tests | `app/llm.py`, `tests/` |
| Session isolation (one in-memory DB per session), upload limits, optional access token | `app/session.py`, `app/main.py` |

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env            # put your ANTHROPIC_API_KEY in it
export $(grep -v '^#' .env | xargs)
uvicorn app.main:app --reload
# open http://localhost:8000
```

To use OpenAI instead: `export LLM_PROVIDER=openai OPENAI_API_KEY=sk-... OPENAI_MODEL=<a tool-calling model>`.

Without any API key the app starts in **demo mode** (a scripted run, handy for checking the UI and approval flow).

Tests: `pytest` (no API key needed; they use a scripted fake LLM).

## Deploy

### Docker (anywhere)
```bash
docker build -t data-agent .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=... -e ACCESS_TOKEN=... data-agent
```

### Render / Railway / Fly.io
1. Push this folder to a GitHub repo.
2. Create a new **Web Service** from the repo (it detects the Dockerfile).
3. Add env vars: `ANTHROPIC_API_KEY`, `ACCESS_TOKEN` (and optionally `MODEL`).
4. Deploy. The app listens on `$PORT`.

**Always set `ACCESS_TOKEN` on a public URL.** Otherwise anyone who finds it can spend your API credits.
The UI asks for the token once per browser tab.

## Known limits (good interview talking points)

- Sessions are in memory with **one worker**. For multiple workers/instances, move sessions to Redis and
  use sticky routing or a task queue for the approval wait.
- Each session has its own DuckDB, but there is no per-user auth or persistent storage.
- No token-cost accounting yet. Natural next step: log tokens per request and add a daily budget cap.
- No eval suite for the real model yet. Next step: 15-20 question/answer pairs on `sample_data/sales.csv`,
  scored on answer correctness and number of steps/tool errors, run in CI.

## Project layout

```
app/        agent loop, tools, SQL guard, LLM adapters, FastAPI server
static/     single-page UI (vanilla JS + Chart.js)
tests/      guardrail, tool, agent-loop and approval tests
sample_data/sales.csv
```
