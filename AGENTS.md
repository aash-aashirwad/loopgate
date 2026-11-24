# loopgate

## Project overview

loopgate is an asynchronous Python research pipeline that pauses for human approval before finalizing a digest. It uses LangGraph for stateful graph execution and checkpoints, bounded agentic research planning and evidence review, Tavily for web research, optional OpenAI or local Ollama planning/synthesis, optional PyTorch local source ranking, optional Langfuse tracing, FastAPI for HTTP access, and Telegram for review notifications and callbacks.

The graph has a bounded research loop and short-circuits provider failures before review:

```text
START -> planner -> researcher -> evidence_review -> compiler -> [interrupt] review_gate -> finalize -> END
                     ^               │                  |
                     └───────────────┘                  └──────> failure -> END on research/compilation error
```

`planner` selects complementary queries with OpenAI, local Ollama, or deterministic heuristics. Model precedence is OpenAI, then Ollama when both base URL/model are configured, then fallback. `researcher` executes one query and normalizes/merges up to five Tavily results. `evidence_review` requests another planned search when source coverage is thin, stopping at the configured search bound, sufficient count/domain diversity, or a pass with no new sources. A follow-up provider failure preserves earlier sources; an initial failure remains fatal. `compiler` creates a Markdown digest with the selected model, or uses a bounded source-excerpt fallback when neither provider is configured, the selected provider fails/times out, or model output fails validation. Successful compilation, including fallback, interrupts **before** `review_gate`; a caller writes an `approved` or `rejected` decision to checkpointed state and resumes the same thread. Research failures, an absence of usable sources, or overall deadline expiry instead terminate through `failure` with public status `failed` and never send an approval prompt. `review_gate` records the decision, and decided runs pass through `finalize`.

The CLI and API share `PipelineRunner`; they are not separate pipeline implementations. There is no frontend, external task queue, or separate worker service.

## Repository layout

```text
pyproject.toml              Package metadata, dependencies, extras, console script
constraints.txt             Verified core and optional CPU-ranking deployment constraints
MANIFEST.in                 Includes environment template, license, and constraints in sdists
README.md                   User setup, API examples, webhook registration, deployment limits
.env.example                Documented environment template; contains placeholders only
.github/workflows/tests.yml Python 3.11/3.12 tests, build, and wheel-install smoke test
.github/workflows/publish.yml Trusted PyPI publishing for published GitHub releases
src/
  main.py                   argparse CLI: run, status, resume, and serve
  config.py                 Frozen Settings dataclass and cached environment loading
  checkpointing.py          MemorySaver/AsyncSqliteSaver selection
  pipeline.py               PipelineRunner, lifecycle errors, PipelineStatus
  api/main.py               FastAPI app factory, routes, Telegram webhook handling
  graph/state.py            GraphState TypedDict and approval types
  graph/graph.py            Graph assembly and review interrupt
  graph/nodes.py            Planning, research, evidence review, compilation, failure, review, finalization
  evaluation.py             Repeatable offline research-quality evaluation and JSON report
  utils/ollama.py           Optional local Ollama chat client using HTTPX
  utils/observability.py    Optional lazy Langfuse run/node/provider tracing
  utils/ranking.py          Optional local source ranking with lazy PyTorch import
  utils/telegram.py         Async Telegram Bot API wrapper
  agents/                   Empty package placeholder; no agents are implemented here
tests/
  test_cli.py               CLI status/resume, cleanup, and configuration checks
  test_config.py            Environment loading and security defaults
  test_pipeline.py          Interrupt/resume, decisions, conflicts, no-LLM fallback
  test_evaluation.py       Labeled quality scores and offline evaluation cases
  test_ollama.py           Ollama HTTP, precedence, telemetry, and fallback behavior
  test_observability.py    Langfuse initialization, sanitization, and failure isolation
  test_failures.py          Provider failures, sanitized errors, fallback recovery
  test_research_quality.py  Source normalization, citations, validation, provider limits
  test_orchestration.py    Agent planning, bounded loops, coverage, partial failures
  test_local_ranking.py    Optional PyTorch ranking, stable ordering, graceful fallback
  test_api.py               API wiring, validation, webhook parsing/retries, secrets
  test_checkpointing.py     Checkpointer selection and SQLite restart persistence
  test_telegram.py          Telegram multipart payloads, errors, disabled mode
data/                       Local SQLite data; gitignored
```

The PyPI distribution is named `loopgate-research`, while the CLI command remains `loopgate`. The import package is literally named `src`. This is a flat setuptools package discovered with `include = ["src*"]`, not the conventional `src/<package>` layout. Keep imports absolute, such as `from src.pipeline import PipelineRunner`.

## Runtime architecture and state

- `GraphState` is a `TypedDict` with `total=False`. Nodes return partial updates containing only changed keys.
- State contains `topic`, `messages`, `research_plan`, `research_step`, `coverage_report`, `raw_data`, `extracted_metrics`, `provider_telemetry`, `compiled_digest`, `approval_status`, and `error`.
- `messages` uses LangGraph's `add_messages` reducer, so message updates append rather than replace the history.
- `PipelineRunner.start()` creates a new thread, initializes state, and drains the graph until the interrupt or failure route under `LOOPGATE_RUN_DEADLINE_SECONDS` (default 300). Deadline expiry writes a sanitized error through the terminal `failure` node, clears any digest, and cannot be resumed. Existing thread IDs raise `PipelineConflict`; start is create-only, including under concurrent calls. `resume()` requires an error-free exact `review_gate` interruption, updates the approval decision, and drains the same graph thread to completion. The deadline excludes time spent waiting for review.
- Each runner serializes start/resume operations per thread with an `asyncio.Lock`. These locks are process-local.
- The API reserves accepted submissions under an app-level `asyncio.Lock`, so same-process immediate polls return `running` and simultaneous duplicate IDs conflict before research starts. Pre-checkpoint background exceptions remain visible as `failed`. This registry is process-local and is removed once checkpoint state exists; it is not a durable queue.
- `PipelineStatus.to_dict()` derives public states `failed`, `awaiting_approval`, `running`, or `completed`, with error state taking precedence over graph next nodes. Unknown threads raise `PipelineNotFound`; resuming anything other than the review interruption raises `PipelineNotAwaitingApproval`.
- Research failures are logged with details and stored as sanitized public errors in graph state. Initial failures terminate before review and do not send Telegram approval prompts; follow-up failures preserve existing sources and reach compilation. OpenAI/Ollama planning failures select heuristic queries. Selected-provider synthesis failures/timeouts and invalid model output instead select the source-excerpt fallback with `fallback_reason`/`model_provider` metadata and no public provider details.
- Tavily results are normalized to bounded `{title, url, content}` records, restricted to HTTP(S) URLs, deduplicated after fragment removal, and capped at five sources/4,000 content characters each. The evidence loop runs at most `LOOPGATE_MAX_RESEARCH_STEPS` searches (default 2, clamped to 1–5) and checkpoints its plan, progress, and coverage report. Optional `LOOPGATE_LOCAL_RANKING=true` retrieves ten candidates and applies deterministic hashed lexical vectors with lazy-imported PyTorch cosine similarity before the five-source cap; missing PyTorch or ranking failure preserves provider order. LLM output must contain the required sections and valid citations. The application appends a deterministic `### Sources` manifest to every reviewable digest.
- The synchronous Tavily client is called through `asyncio.to_thread` with a 30-second search timeout. OpenAI and Ollama use a 60-second timeout, a 300-token planning cap, and a 1,200-token synthesis cap; pipeline graph APIs are awaited asynchronously. Ollama uses non-streaming `/api/chat` through HTTPX and never pulls models automatically.
- `provider_telemetry` records per-provider request counts, individual/cumulative millisecond latency, last operation/status, and normalized OpenAI/Ollama token usage when supplied. The bounded request history contains only sanitized operation/timing/status/token fields, never prompts, source content, credentials, or provider exception details. `PipelineStatus.to_dict()` exposes it as `provider_telemetry`, including after SQLite restart.
- Optional Langfuse tracing uses the `observability` extra and lazy SDK import. Run/review observations contain nested node/provider spans with sanitized metadata, token usage, and latency; source excerpts, full digests, credentials, and provider exceptions are not traced. Missing configuration/SDK and tracing failures are no-ops, and runner shutdown flushes traces.
- `python -m src.evaluation` runs four labeled offline fixtures through the real graph and emits JSON scores for citation accuracy, coverage, labeled factual consistency, and fallback quality. This deterministic evaluation does not establish live-model factual correctness.
- Telegram digests are split without truncation into ordered messages of at most 4,096 characters, with approval buttons only on the final part. Delivery stops and returns `False` when any part fails; Telegram failures do not crash the pipeline.

### Checkpointing

The default is an in-process `MemorySaver`, so state does not survive process restarts. Setting `LOOPGATE_CHECKPOINT_DB` selects `AsyncSqliteSaver`, creates missing parent directories, and persists checkpoints across runner/process recreation.

SQLite support requires the `sqlite-checkpointer` extra. Construct a durable runner inside a running event loop; FastAPI does this in its lifespan handler. Call `PipelineRunner.aclose()` on shutdown so the aiosqlite helper thread does not keep the process alive. The CLI already does this in `finally`, and the API lifespan closes runners it created itself.

SQLite persistence does not make per-thread locks distributed, and the in-memory default is not shared between processes.

## Configuration and security

`src/config.py` loads `.env` at import time without overriding real environment variables. `get_settings()` is cached; after changing environment variables in a test or long-lived process, call `get_settings.cache_clear()`. Empty values and placeholders beginning with `your_`, `changeme`, or `replace_me` are treated as unconfigured.

| Variable | Behavior |
| --- | --- |
| `TAVILY_API_KEY` | Required for real research; checked by CLI, readiness, and API submission |
| `LOOPGATE_ENV` | Defaults to `development`; `production` requires API and webhook secrets |
| `LOOPGATE_API_KEY` | Compared with `X-API-Key` for research/status; required in production |
| `OPENAI_API_KEY` | Optional; takes precedence over Ollama for planning/synthesis |
| `OPENAI_MODEL` | OpenAI model, default `gpt-4o-mini` |
| `OLLAMA_BASE_URL`, `OLLAMA_MODEL` | Optional local provider used when OpenAI is absent; both required, otherwise heuristic/source fallback applies |
| `LOOPGATE_MAX_RESEARCH_STEPS` | Bounded planner/researcher loop; default 2, clamped to 1–5 |
| `LOOPGATE_RUN_DEADLINE_SECONDS` | Positive finite overall graph-execution deadline; default 300 seconds, excluding review wait time |
| `LOOPGATE_LOCAL_RANKING` | Defaults to false; true enables optional local PyTorch ranking |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | Both are required to enable Telegram delivery |
| `TELEGRAM_WEBHOOK_SECRET` | Shared secret compared against `X-Telegram-Bot-Api-Secret-Token` |
| `LOOPGATE_CHECKPOINT_DB` | Optional SQLite file path; `:memory:` is also handled specially |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | Both keys enable optional sanitized tracing with the `observability` extra; host defaults to Langfuse Cloud |

Security rules for changes:

- Never commit `.env`, real credentials, or checkpoint contents. `.env`, `.env.local`, and `data/` are gitignored; use `.env.example` for placeholders.
- `LOOPGATE_ENV=production` fails application creation unless `LOOPGATE_API_KEY` and `TELEGRAM_WEBHOOK_SECRET` are configured. Production also rejects direct non-Telegram approval payloads. Development retains optional API authentication and unsigned local testing with a warning.
- Research/status API keys, webhook secrets, and configured Telegram chat IDs use `secrets.compare_digest`; preserve constant-time comparison when changing validation. Real callbacks must match `TELEGRAM_CHAT_ID` when configured.
- Development mode without `LOOPGATE_API_KEY` leaves research endpoints unauthenticated. Bind development servers locally unless access control is supplied externally.
- API-created thread IDs are limited to 48 characters and `[A-Za-z0-9_-]+`. Telegram callback data is `approve:<thread_id>` or `reject:<thread_id>` and must remain within 64 characters as enforced by the client.
- Telegram messages are capped at 4,096 characters; long digests use lossless multipart delivery rather than truncation. Source content is capped at 4,000 characters per result in checkpoints and LLM prompts.
- Checkpoints can contain source text, prompts/messages, digests, and errors; protect the database accordingly.
- Tests must continue to use fakes or mock transports, never real API keys or live provider calls.

## Setup, build, and run commands

Python 3.11 or newer is required. The project uses setuptools with the PEP 517 `setuptools.build_meta` backend. `constraints.txt` captures the verified core runtime set and optional CPU-ranking packages for constrained deployment installs; `MANIFEST.in` includes it with sdists.

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Install durable checkpoint support when needed:

```bash
pip install -e ".[sqlite-checkpointer]"
# Or install both extras together:
pip install -e ".[dev,sqlite-checkpointer]"
```

Install optional Langfuse support separately; it is lazy-imported only when both keys are configured:

```bash
pip install -e ".[observability]"
```

Install optional local ranking separately; PyTorch is never a default dependency and is imported only when ranking is enabled:

```bash
pip install -c constraints.txt -e ".[local-ranking]" \
  --extra-index-url https://download.pytorch.org/whl/cpu
# Set LOOPGATE_LOCAL_RANKING=true to activate it.
```

The pinned CPU build is verified on Python 3.11, 3.12, and 3.14. The editable install exposes `loopgate = "src.main:main"`. These forms are equivalent:

```bash
loopgate run --topic "LangGraph human-in-the-loop patterns"
python -m src.main run --topic "LangGraph human-in-the-loop patterns"
```

For a non-interactive CLI run, append `--decision approve` or `--decision reject`. An optional `--thread-id` selects the checkpoint thread. `loopgate status <thread_id>` inspects durable state, and `loopgate resume <thread_id> --decision approve|reject` resumes it after restart. These commands construct and close runners inside async functions and do not require provider keys. Telegram digest delivery belongs to the API path, not the CLI.

Start the API with either:

```bash
python -m src.main serve --host 127.0.0.1 --port 8000
uvicorn src.api.main:app --reload
```

API surface:

- `GET /` lists endpoints.
- `GET /health` is liveness; `GET /health/ready` reports Tavily readiness and returns 503 when unconfigured.
- `POST /research` accepts a topic of 3–500 characters after trimming plus an optional thread ID, returns HTTP 202, and schedules research with FastAPI `BackgroundTasks`. Missing Tavily configuration returns 503. Existing or reserved thread IDs return HTTP 409; the app reservation and runner create-only guard handle same-process races.
- `GET /research/{thread_id}` uses the lifespan runner and returns checkpoint or accepted-submission status, including sanitized `provider_telemetry`; `include_digest` and `include_messages` query flags control optional fields. Research/status routes require `X-API-Key` when `LOOPGATE_API_KEY` is configured.
- `POST /webhook/telegram` accepts Telegram callback queries. For local testing it also accepts `{"thread_id": "...", "action": "approve"}` (or `reject`). Unknown/already-decided callbacks remain HTTP 200; unexpected resume failures return HTTP 503 and ask the operator to retry.

See `README.md` for request examples and Telegram `setWebhook` registration. Runtime packaging is limited to the Python package; no Dockerfile, docker-compose file, process-manager configuration, or automated deployment process is present. GitHub Actions tests Python 3.11/3.12 and builds/installs the wheel. API background work and accepted-submission tracking are in-process; supported production-like use is one worker with explicit SQLite, persistent storage, backups, and an HTTPS webhook endpoint.

## Testing instructions

The tests use `unittest`, including `unittest.IsolatedAsyncioTestCase` for async code. Run the full suite without pytest:

```bash
python -m unittest discover -s tests -v
```

Run one test module with discovery:

```bash
python -m unittest discover -s tests -p "test_pipeline.py" -v
```

If the `dev` extra is installed, pytest and pytest-asyncio are available and this also works:

```bash
pytest -q
```

Testing conventions:

- Patch collaborators at their use site, for example `src.graph.nodes.TavilyClient`, `src.graph.nodes.ChatOpenAI`, `src.graph.nodes.OllamaChatClient`, `src.graph.nodes.rank_sources`, and `src.graph.nodes.get_settings`. Stub planning as well as synthesis in failure tests so every graph entry point remains offline. Patch `src.utils.ranking.import_module` for ranker unit tests and `src.utils.observability.import_module` for Langfuse tests; no test needs real PyTorch, Ollama, or Langfuse services.
- API tests inject fake runners and Telegram clients through `create_app()` and use FastAPI `TestClient` as a context manager so lifespan cleanup runs. Keep the default-wiring regression test that patches `PipelineRunner` construction without injecting a runner. Security tests cover API keys, production requirements, and Telegram chat authorization.
- CLI tests patch `src.main.PipelineRunner`, capture terminal output, and assert runner cleanup on success and failure.
- Telegram HTTP tests use `httpx.MockTransport`.
- Pipeline tests force `LOOPGATE_CHECKPOINT_DB` empty and clear the settings cache to avoid leaking developer configuration into tests. Patch `src.pipeline.get_settings` for short deadline tests and `src.graph.nodes.get_settings` for provider selection.
- SQLite tests use temporary directories and close connections. They are skipped when the optional SQLite extra is unavailable; install that extra when changing checkpoint behavior so those tests actually execute.
- Add regression coverage near the affected module and preserve the no-network test suite.

## Code style and change guidelines

- Match the existing Python style: four-space indentation, `from __future__ import annotations`, modern built-in generic types and `X | None`, type hints on public functions, and module/class/function docstrings for behavior and lifecycle constraints.
- Use `@dataclass(slots=True)` for mutable snapshots/clients as appropriate; `Settings` is frozen. Keep configuration typed and centralized rather than reading environment variables throughout nodes.
- Use `logging` in library/runtime code; terminal `print()` output belongs in the CLI. Preserve exception chaining for HTTP/configuration translation and existing domain-specific pipeline errors.
- Keep the graph asynchronous. Offload blocking provider calls rather than blocking the event loop.
- When adding state, update `GraphState`, initial state in `PipelineRunner.start()`, affected node updates, status serialization, and tests together. Return partial node updates and respect the `add_messages` reducer.
- Preserve the bounded `planner -> researcher -> evidence_review` loop and the interrupt-before-`review_gate` contract for successful compilation. Keep the failure short-circuit before review, `PipelineRunner.start()` create-only, the exact review interruption requirement on resume, checkpointed decisions, and same-thread continuation; do not rerun research or compilation to apply a decision.
- Preserve graceful degradation: no OpenAI/Ollama configuration selects heuristic planning and the visibly labeled source-backed compiler fallback; planning or synthesis failures do not expose provider details or fail usable research. OpenAI takes precedence over Ollama, and a selected-provider failure uses fallbacks rather than silently switching providers. Missing Telegram configuration disables delivery, and Telegram failures do not fail research. Initial research failures and no usable sources remain fatal, while follow-up failures preserve earlier evidence. PyTorch belongs only to the `local-ranking` extra and Langfuse only to `observability`; both must remain lazy and optional, and their absence or failure must preserve research behavior.
- Preserve source integrity: normalize and bound provider results before checkpointing, validate required sections/citation IDs, and append source manifests deterministically. Do not accept model-supplied source URLs as validated provenance or reintroduce silent digest truncation.
- There is no configured formatter, linter, or type checker. Follow surrounding formatting and verify changes with the relevant unit tests plus the full suite.
