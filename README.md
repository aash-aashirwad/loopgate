# loopgate

A stateful multi-agent research pipeline built on [LangGraph](https://www.langchain.com/langgraph)
that pauses at a human-in-the-loop checkpoint, waits for approval via Telegram, and resumes
the graph from a persisted state.

## Architecture

```text
START -> planner -> researcher -> evidence_review -> compiler
                     ^               │                 │
                     └───────────────┘                 ├──> [INTERRUPT before review_gate]
                     bounded follow-up                 │             approve/reject
                                                       │                  review_gate
                                                       │                      │
                                                       └──> failure ──> END   finalize
                                                                                │
                                                                               END
```

- **State** – `GraphState` tracks the topic, messages, research plan and progress,
  evidence coverage, normalized sources, compiled digest, `approval_status`
  (`pending` | `approved` | `rejected`), and any provider error. Public run states are
  `running`, `awaiting_approval`, `completed`, and `failed`; status also exposes
  `research_step`, coverage metadata, and sanitized per-provider request telemetry.
- **Checkpoints** – in-process `MemorySaver` by default; set `LOOPGATE_CHECKPOINT_DB`
  to a SQLite file path and every `PipelineRunner` (CLI and API) uses a durable
  `AsyncSqliteSaver` persisted across restarts (`pip install -e ".[sqlite-checkpointer]"`;
  the parent directory is created automatically).
- **Nodes** – `research_planner_node` uses OpenAI or local Ollama to select
  complementary queries when configured, or a deterministic heuristic plan otherwise. `research_node` executes one
  Tavily query at a time. `evidence_review_node` checks source count and domain diversity,
  then loops back for another planned search or advances to `digest_compiler_node`.
  The loop stops at `LOOPGATE_MAX_RESEARCH_STEPS` (default 2, maximum 5), when evidence
  is sufficient, or when a follow-up adds no new sources. A failed follow-up retains
  earlier usable sources; an initial research failure or absence of usable sources remains
  fatal. The compiler, review gate, and finalizer preserve the existing approval lifecycle.
- **Run deadline** – graph execution is bounded by `LOOPGATE_RUN_DEADLINE_SECONDS`
  (default 300 seconds). Expiry creates a terminal `failed` checkpoint with no digest
  or approval prompt. Time spent waiting for a human decision is not part of this deadline.
- **API** – FastAPI gateway exposes `POST /research` (background execution + optional
  Telegram delivery), `GET /research/{thread_id}`, `GET /health/ready`, and
  `POST /webhook/telegram`. `LOOPGATE_API_KEY` protects research/status with `X-API-Key`;
  Telegram webhooks validate their secret and configured chat.
- **CLI** – `run`, `status`, and `resume` share the same checkpointed runner. `--decision approve`
  is useful for scripted/testing flows.

## Setup

Python 3.11 or newer is required. Install the published distribution with:

```bash
pip install loopgate-research
```

The PyPI distribution is named `loopgate-research`; the CLI command remains `loopgate`.
For local development, clone the repository and install it with test and SQLite support:

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev,sqlite-checkpointer]"
cp .env.example .env
# Add TAVILY_API_KEY and optionally OpenAI/Ollama, API-security, and Telegram keys.
```

### Optional local Ollama models

Model provider precedence is **OpenAI → Ollama → heuristic planning/source excerpts**.
OpenAI remains backward-compatible and takes precedence whenever its key is configured.
To use Ollama, leave OpenAI unconfigured, install and start Ollama separately, pull a
local model, and set both values:

```bash
ollama pull qwen3:4b
# .env:
# OLLAMA_BASE_URL=http://127.0.0.1:11434
# OLLAMA_MODEL=qwen3:4b
```

Loopgate calls Ollama's non-streaming `/api/chat` endpoint through HTTPX; it does not
install Ollama or download models. Planning and synthesis retain the same 60-second
timeout, output bounds, citation validation, telemetry, and graceful fallbacks as OpenAI.
See the [Ollama API documentation](https://docs.ollama.com/api/introduction).

PyTorch is not part of the default runtime. To enable optional local source ranking:

```bash
pip install -c constraints.txt -e ".[local-ranking]" \
  --extra-index-url https://download.pytorch.org/whl/cpu
# Then set LOOPGATE_LOCAL_RANKING=true in .env
```

The constraints pin the CPU builds verified on Python 3.11, 3.12, and 3.14. The test
environment used approximately 1.1 GB on disk and 366 MiB peak resident memory.

The ranker hashes lexical features locally and uses PyTorch cosine similarity to order
up to ten candidates before selecting five. It downloads no model and sends no source
text to another service. If PyTorch is unavailable or ranking fails, loopgate retains
provider ordering and continues research.

For a runtime installation using the verified dependency versions:

```bash
pip install -c constraints.txt ".[sqlite-checkpointer]"
```

## Usage

### CLI (local, with human prompt)

```bash
python -m src.main run -t "Arch Linux system telemetry automation workflows"
```

The CLI prints the digest in the terminal and pauses until you type `approve` or
`reject` (or pass `--decision approve`). Telegram delivery is handled by the API path.
With `LOOPGATE_CHECKPOINT_DB` configured, inspect or resume a run after restarting:

```bash
loopgate status <thread_id>
loopgate resume <thread_id> --decision approve
loopgate resume <thread_id> --decision reject
```

If neither OpenAI nor Ollama is configured, planning uses deterministic query templates
and the compiler assembles the digest from bounded source excerpts. The same compiler
fallback is used after the selected model provider fails, times out, or returns invalid
output, with the reason recorded in the digest and run metadata. Planning failures
likewise fall back to heuristic queries without failing research.

Tavily results are normalized, limited to five HTTP(S) sources, deduplicated by URL,
and bounded to 4,000 content characters per source. Model output must contain the
required sections and valid inline citations. Every reviewable digest ends with an
application-generated `### Sources` manifest mapping citation numbers to source URLs.

### Run deadlines and provider telemetry

`LOOPGATE_RUN_DEADLINE_SECONDS` bounds each research execution from planning through
compilation (default 300 seconds; positive finite values only). A run that exceeds the
deadline ends as `failed`, cannot be resumed, and does not send a Telegram approval
request. Existing provider timeouts and fallback behavior still apply within this limit.

Checkpointed state and `GET /research/{thread_id}` expose a `provider_telemetry` object
keyed by `tavily` and the selected model provider (`openai` or `ollama`). Each provider entry contains:

- `request_count`, `total_latency_ms`, `last_operation`, and `last_status`.
- A bounded `requests` history with per-call operation, `latency_ms`, and status.
- Aggregated `token_usage` (`input_tokens`, `output_tokens`, and `total_tokens`) when
  OpenAI or Ollama supplies usage; individual model request entries include the same data.

Telemetry contains no prompts, source content, credentials, or provider exception text.
It is preserved in SQLite checkpoints and remains available after approval or rejection.

### Optional Langfuse tracing

Install the separate observability extra and configure both Langfuse keys:

```bash
pip install -e ".[observability]"
# Set LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, and optionally LANGFUSE_HOST.
```

Research/review runs then create nested node and provider observations with model names,
token usage, latency, coverage, fallback, and terminal status. Traces exclude source
excerpts, full digests, credentials, and provider exception details. Missing packages,
initialization failures, and export failures leave research behavior unchanged. CLI/API
shutdown flushes queued traces. See the [Langfuse Python SDK documentation](https://langfuse.com/docs/sdk/python/sdk-v3).

### FastAPI server

```bash
python -m src.main serve --host 127.0.0.1 --port 8000
# or: uvicorn src.api.main:app --reload
```

`/health` is a liveness check. `/health/ready` returns HTTP 503 until `TAVILY_API_KEY`
is configured; research submissions are also rejected with 503 in that state.

For production, set `LOOPGATE_ENV=production`, `LOOPGATE_API_KEY`, and
`TELEGRAM_WEBHOOK_SECRET`. Startup fails if either secret is missing, and unsigned
non-Telegram approval payloads are disabled. Use one Uvicorn worker with a persistent
SQLite path. Accepted submissions, per-thread locks, and in-memory checkpoints are
process-local; SQLite does not make multiple workers safe or queue accepted work
across restarts. Deploy behind HTTPS with appropriate database backups and permissions.
A production-like process launch is:

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Only expose that process through the HTTPS reverse proxy, then register the Telegram
webhook below. The repository does not include a hosted deployment or public hostname.

Start a run:

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $LOOPGATE_API_KEY" \
  -d '{"topic": "LangGraph human-in-the-loop patterns"}'
```

Topics are trimmed before execution. Thread IDs are create-only: submitting an existing
or currently accepted ID returns HTTP 409 instead of rerunning research or replacing its
review state. Immediate polls return `running` before the first checkpoint; failures
before checkpoint creation remain visible as `failed` in the running process.

Check status / digest:

```bash
curl -H "X-API-Key: $LOOPGATE_API_KEY" http://localhost:8000/research/<thread_id>
```

Failed or empty runs do not produce Telegram approval prompts. Only a run paused at
`review_gate` can be resumed. Digests longer than Telegram's 4,096-character message
limit are delivered as ordered parts without truncation; approval buttons appear only
on the final part.

Resume from Telegram or a test webhook:

```bash
curl -X POST http://localhost:8000/webhook/telegram \
  -H "Content-Type: application/json" \
  -H "X-Telegram-Bot-Api-Secret-Token: $TELEGRAM_WEBHOOK_SECRET" \
  -d '{"callback_query":{"id":"cq_1","data":"approve:<thread_id>","message":{"chat":{"id":<telegram_chat_id>}}}}'
```

In development, you can also POST `{"thread_id": "...", "action": "approve"}` for local
testing. Real callbacks must originate from the configured `TELEGRAM_CHAT_ID` when set.
Duplicate or already-decided callbacks remain harmless; transient resume failures return
HTTP 503 so Telegram can retry instead of acknowledging a decision that was not applied.

### Telegram webhook registration

```bash
curl "https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/setWebhook" \
  -d "url=https://your-host/webhook/telegram" \
  -d "secret_token=$TELEGRAM_WEBHOOK_SECRET"
```

Telegram delivers `callback_data` as `approve:<thread_id>` or `reject:<thread_id>`.
Thread ids are limited to 48 characters so callback data stays under Telegram's
64-byte limit.

## Testing

```bash
python -m unittest discover -s tests -v
# or, if you installed the dev extra:
pytest -q
```

Tests cover graph planning and bounded evidence loops, overall deadlines, provider
telemetry, interrupt/resume, CLI lifecycle, API authorization/readiness, submission
tracking, source normalization, citation validation, optional local ranking and its
fallbacks, provider failure routing, webhook validation/retries, SQLite persistence,
and complete multipart Telegram delivery without making live API calls.

### Research-quality evaluation

Run the repeatable offline evaluation with:

```bash
python -m src.evaluation
```

Four labeled fixtures exercise valid synthesis, invalid-citation fallback, provider-error
fallback, and unconfigured-model fallback through the real graph. The JSON report scores
citation accuracy, source/domain coverage, factual consistency of labeled source-backed
claims, and fallback quality. It also includes provider telemetry and an overall score.
These fixtures validate pipeline behavior deterministically; they do not prove that every
live model statement is true. Live provider quality still needs separate labeled review.

Build and smoke-test the distributions with:

```bash
python -m build
pip install --force-reinstall --no-deps dist/*.whl
loopgate --help
```

GitHub Actions runs the suite on Python 3.11 and 3.12 and builds/installs the wheel.
Publishing a GitHub release builds its distributions and publishes them to PyPI as
`loopgate-research` using a trusted publisher; no PyPI API token is stored in GitHub.

## Environment variables

See [`.env.example`](.env.example) for the full list:

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | OpenAI key for research planning and digest synthesis; takes precedence over Ollama |
| `OPENAI_MODEL` | Model name (default `gpt-4o-mini`) |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | Optional local model endpoint and model; both required when OpenAI is absent |
| `TAVILY_API_KEY` | Tavily key for web research and API readiness |
| `LOOPGATE_MAX_RESEARCH_STEPS` | Maximum planned searches per run; default 2, clamped to 1–5 |
| `LOOPGATE_RUN_DEADLINE_SECONDS` | Overall planning-through-compilation deadline; default 300 seconds |
| `LOOPGATE_LOCAL_RANKING` | Opt-in PyTorch query-relevance ranking; default `false` |
| `LOOPGATE_ENV` | `development` by default; `production` enforces security configuration |
| `LOOPGATE_API_KEY` | `X-API-Key` required for research/status when configured; required in production |
| `TELEGRAM_BOT_TOKEN` | Bot that delivers approval prompts |
| `TELEGRAM_CHAT_ID` | Chat that receives digests and is authorized to approve them |
| `TELEGRAM_WEBHOOK_SECRET` | Shared secret checked on every webhook call |
| `LOOPGATE_CHECKPOINT_DB` | Optional SQLite path for durable checkpoints (extras required) |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` | Enable sanitized tracing when both are set and the `observability` extra is installed |
| `LANGFUSE_HOST` | Langfuse cloud/self-hosted base URL; default `https://cloud.langfuse.com` |

## Layout

```text
src/
  api/main.py         FastAPI app factory + webhook validation
  graph/state.py      GraphState TypedDict
  graph/nodes.py      planner / researcher / evidence review / compiler / review / finalize
  graph/graph.py      bounded research loop with the review interrupt
  pipeline.py         PipelineRunner: start, resume, status
  evaluation.py       Repeatable offline research-quality JSON evaluation
  utils/ollama.py     Optional local Ollama chat client
  utils/observability.py Lazy optional Langfuse tracing
  utils/ranking.py    Lazy optional PyTorch source ranking
  utils/telegram.py   Telegram Bot API client
  config.py           env-backed Settings
  main.py             CLI (run / status / resume / serve)
tests/                unit + integration tests with fakes
constraints.txt       Verified core and optional CPU-ranking constraints
.github/workflows/    Test, build, and wheel-install CI
```
