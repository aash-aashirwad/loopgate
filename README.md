# loopgate

A stateful multi-agent research pipeline built on [LangGraph](https://www.langchain.com/langgraph)
that pauses at a human-in-the-loop checkpoint, waits for approval via Telegram, and resumes
the graph from a persisted state.

## Architecture

```text
START -> researcher (Tavily) -> compiler (OpenAI) -> [INTERRUPT before review_gate]
                                   │                            │
                                   │                       approve/reject
                                   │                            │
                                   └────────> END on error    review_gate
                                                                │
                                                               finalize
                                                                │
                                                               END
```

- **State** – `GraphState` tracks the topic, messages, scraped results, compiled digest,
  `approval_status` (`pending` | `approved` | `rejected`), and any provider error.
  Public run states are `running`, `awaiting_approval`, `completed`, and `failed`.
- **Checkpoints** – in-process `MemorySaver` by default; set `LOOPGATE_CHECKPOINT_DB`
  to a SQLite file path and every `PipelineRunner` (CLI and API) uses a durable
  `AsyncSqliteSaver` persisted across restarts (`pip install -e ".[sqlite-checkpointer]"`;
  the parent directory is created automatically).
- **Nodes** – `research_node` queries Tavily, `digest_compiler_node` synthesizes sources
  with `ChatOpenAI`, `review_gate_node` records the decision, `finalize_node` closes the run.
  Research failures or an absence of usable sources terminate the run as `failed` before
  human review. OpenAI failures, timeouts, and invalid model output instead produce a
  visibly labeled source-backed fallback that still reaches review. Provider exception
  details remain in server logs rather than public status payloads.
- **API** – FastAPI gateway exposes `POST /research` (background execution + optional
  Telegram delivery), `GET /research/{thread_id}`, and `POST /webhook/telegram`
  (validates `X-Telegram-Bot-Api-Secret-Token` when configured).
- **CLI** – `python -m src.main run --topic "..."` runs interactively; `--decision approve`
  is useful for scripted/testing flows.

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
# Add OPENAI_API_KEY, TAVILY_API_KEY, and optionally Telegram/Langfuse keys.
```

## Usage

### CLI (local, with human prompt)

```bash
python -m src.main run -t "Arch Linux system telemetry automation workflows"
```

The CLI prints the digest in the terminal and pauses until you type `approve` or
`reject` (or pass `--decision approve`). Telegram delivery is handled by the API path.

If `OPENAI_API_KEY` is not set (or commented out in `.env`), the compiler skips the
LLM entirely and assembles the digest from bounded source excerpts. The same fallback
is used after OpenAI failures, timeouts, or output validation errors, with the reason
recorded in the digest and run metadata.

Tavily results are normalized, limited to five HTTP(S) sources, deduplicated by URL,
and bounded to 4,000 content characters per source. Model output must contain the
required sections and valid inline citations. Every reviewable digest ends with an
application-generated `### Sources` manifest mapping citation numbers to source URLs.

### FastAPI server

```bash
python -m src.main serve --host 127.0.0.1 --port 8000
# or: uvicorn src.api.main:app --reload
```

Start a run:

```bash
curl -X POST http://localhost:8000/research \
  -H "Content-Type: application/json" \
  -d '{"topic": "LangGraph human-in-the-loop patterns"}'
```

Topics are trimmed before execution. Thread IDs are create-only: submitting an existing
ID returns HTTP 409 instead of rerunning research or replacing its review state.

Check status / digest:

```bash
curl http://localhost:8000/research/<thread_id>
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
  -d '{"callback_query":{"id":"cq_1","data":"approve:<thread_id>"}}'
```

You can also POST `{"thread_id": "...", "action": "approve"}` for local testing.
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

Tests cover graph interrupt/resume, lifecycle conflicts, source normalization,
citation validation, fallback synthesis, provider failure routing, production API
wiring, webhook validation/retries, SQLite persistence, and complete multipart
Telegram delivery without making live API calls.

## Environment variables

See [`.env.example`](.env.example) for the full list:

| Variable | Purpose |
| --- | --- |
| `OPENAI_API_KEY` | OpenAI key for digest synthesis |
| `OPENAI_MODEL` | Model name (default `gpt-4o-mini`) |
| `TAVILY_API_KEY` | Tavily key for web research |
| `TELEGRAM_BOT_TOKEN` | Bot that delivers approval prompts |
| `TELEGRAM_CHAT_ID` | Chat that receives digests |
| `TELEGRAM_WEBHOOK_SECRET` | Shared secret checked on every webhook call |
| `LOOPGATE_CHECKPOINT_DB` | Optional SQLite path for durable checkpoints (extras required) |
| `LANGFUSE_*` | Reserved for optional observability wiring |

## Layout

```text
src/
  api/main.py         FastAPI app factory + webhook validation
  graph/state.py      GraphState TypedDict
  graph/nodes.py      research / compiler / review / finalize nodes
  graph/graph.py      compiled LangGraph with the review interrupt
  pipeline.py         PipelineRunner: start, resume, status
  utils/telegram.py   Telegram Bot API client
  config.py           env-backed Settings
  main.py             CLI (run / serve)
tests/                unit + integration tests with fakes
```
