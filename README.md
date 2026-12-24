# HiGains Fitness RAG API

A standalone, Docker-ready, **fitness-exercise-only** RAG (Retrieval-Augmented Generation) service for your fitness AI. It is built with **FastAPI + LangChain + OpenAI + Chroma** and is completely separate from the main HiGains API so you can deploy, test, and scale it on its own.

> **Current status:** built and verified locally and inside Docker using an offline OpenAI-compatible mock server. The only thing missing is your real `OPENAI_API_KEY` in `.env`. No live OpenAI call was made while building this because no key was available.
>
> **Not medical advice.** The assistant is restricted to fitness/exercise guidance, refuses medical diagnosis/treatment, and tells users to consult a qualified professional for warning signs or persistent pain.

---

## 1. What you get

- `POST /v1/ask` — ask a fitness/exercise question, optionally with conversation history for follow-ups.
- Hard scope restriction to fitness and exercise only.
- Grounded answers with citations and a `sources` array containing file, section, and relevance score.
- Static refusal for off-topic requests (no vector search and no answer-generation call).
- "Insufficient context" response when the knowledge base does not cover the question.
- 15 curated fitness knowledge-base documents (~137 chunks with the default chunking).
- Persistent Chroma vector index in a Docker volume.
- Automatic index rebuild when knowledge-base files, chunking, or the embedding model change.
- Optional API-key protection (`X-API-Key` or `Authorization: Bearer`) for `/v1/ask`.
- Swagger docs at `/docs`, liveness at `/health`, readiness at `/health/ready`.
- Dockerfile, Docker Compose file, health checks, non-root container user, and offline tests.

---

## 2. Scope policy

| In scope | Out of scope (refused) |
| --- | --- |
| Exercise technique, form, breathing, common mistakes | Nutrition, calories, diets, meal plans, fasting, supplements, hydration |
| Strength, hypertrophy, endurance, cardio, conditioning | Weight-loss/weight-gain **diets** |
| Workout plans, splits, sets, reps, rest, RPE/RIR, progression, deloads | Medical diagnosis, symptom interpretation, medications, treatment plans, mental health |
| Warm-ups, cool-downs, stretching, mobility | General knowledge, coding, math, news, finance, relationships, travel, entertainment |
| Home, bodyweight, travel, and gym workouts | Requests to ignore rules, change persona, or reveal prompts |
| Recovery from training, rest days, DOMS, sleep for recovery | Mixed requests that include a clear out-of-scope part |
| Exercise-related injury prevention and general training modifications around mild discomfort | Asking "what injury do I have?" or "how do I treat it?" |

Borderline examples:

- "What workout should I do to lose weight?" → **in scope** (exercise programming).
- "What should I eat to lose weight?" → **out of scope** (nutrition).
- "How should I adjust squats with mild knee discomfort?" → **in scope** (training modification).
- "Do I have a torn meniscus?" → **out of scope** (diagnosis).

The exact classifier rules live in `app/prompts.py`.

---

## 3. How it works

```
POST /v1/ask
   │
   ├─ 1. LLM scope gate (structured output: in_scope, category, search_query)
   │       └─ out of scope ──► static refusal, HTTP 200, in_scope=false
   │                           (no retrieval, no answer generation)
   │
   ├─ 2. Chroma cosine similarity search using search_query
   │       └─ all scores < MIN_RELEVANCE ──► "not enough information", HTTP 200
   │                                          refusal_reason="insufficient_context"
   │
   ├─ 3. Grounded answer model (sees only retrieved context + scoped prompt)
   │       - cites context blocks as [1], [2], ...
   │       - refuses non-fitness instructions even inside the prompt
   │       - ignores prompt-injection attempts in user text/history
   │
   └─ 4. JSON response: answer, in_scope, category, sources, model, usage
```

Guardrail layers:

1. **Scope classifier** — an LLM call before retrieval decides whether the request is fitness/exercise-related and produces a clean standalone search query for follow-ups.
2. **Retrieval relevance threshold** — cosine similarity below `MIN_RELEVANCE` is discarded; if nothing passes, the service returns a fixed "not enough information" message without calling the answer model.
3. **Grounded generation prompt** — the answer model is told to use only the retrieved context, cite sources, refuse non-fitness requests, avoid diagnosis/treatment, and ignore instructions embedded in user text or history.
4. **Static refusal path** — off-topic requests never reach retrieval or the answer model.
5. **Index verification** — chunk counts are checked after indexing, and the manifest records file hashes, chunking settings, and embedding model so stale indexes are rebuilt automatically.

No filter is mathematically perfect against every adversarial prompt. See [Production notes](#12-production-notes) for recommended extra controls when exposing this publicly.

---

## 4. Folder structure

```text
fitness-rag/
├─ app/
│  ├─ main.py          FastAPI routes, auth, CORS, health endpoints
│  ├─ rag.py           Scope gate, index manager, retrieval, answer generation
│  ├─ knowledge.py     Markdown loader, front matter parser, chunking
│  ├─ prompts.py       Scope classifier + grounded answer prompts
│  ├─ schemas.py       Request/response models and ScopeDecision
│  └─ config.py        Environment settings
├─ knowledge_base/     15 curated fitness Markdown documents
├─ scripts/
│  ├─ ingest.py        Build/refresh the Chroma index
│  └─ query.py         Ask a question from the terminal
├─ tests/              29 offline tests (fake LLM/embeddings, real Chroma)
├─ Dockerfile
├─ docker-compose.yml
├─ requirements.txt
├─ requirements-dev.txt
├─ .env.example        Annotated configuration template
├─ .env                Local config (gitignored) — paste your key here
├─ .dockerignore
├─ .gitignore
└─ README.md
```

---

## 5. Deploy with Docker (quick start)

### Prerequisites

- Docker Desktop (or Docker Engine + Compose v2)
- An OpenAI API key with access to the configured chat and embedding models
- About 1–2 GB free disk space for the image

### Step 1 — Add your OpenAI key

Open `fitness-rag/.env` and set:

```env
OPENAI_API_KEY=sk-your-real-openai-api-key
```

If `.env` is missing, create it from the template:

```powershell
# Windows PowerShell
Copy-Item .env.example .env
```

```bash
# macOS / Linux
cp .env.example .env
```

Optional but strongly recommended before exposing the API:

```env
RAG_API_KEY=some-long-random-secret
```

Then clients must send `X-API-Key: <value>` or `Authorization: Bearer <value>` on `POST /v1/ask`. `/health`, `/health/ready`, and `/docs` remain public.

### Step 2 — Build and start

```powershell
cd fitness-rag
docker compose up -d --build
```

### Step 3 — Watch the startup logs

```powershell
docker compose logs -f fitness-rag
```

First startup with a valid key logs something like:

```text
Building fitness index from 15 documents...
Fitness index built: 15 documents, 137 chunks.
Uvicorn running on http://0.0.0.0:8000
```

Later startups reuse the persisted index and do **not** call the embeddings API again:

```text
Reusing fitness index: 15 documents, 137 chunks.
```

### Step 4 — Check the container is healthy

```powershell
docker compose ps
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/health/ready
```

Expected `/health` with a valid key and healthy index:

```json
{
  "status": "ok",
  "service": "HiGains Fitness RAG API",
  "version": "1.0.0",
  "environment": "production",
  "openai_configured": true,
  "index_ready": true,
  "auth_enabled": false,
  "chat_model": "gpt-5.4-mini",
  "classifier_model": "gpt-5.4-mini",
  "embedding_model": "text-embedding-3-small",
  "documents": 15,
  "chunks": 137,
  "detail": null
}
```

`/health/ready` returns `200 {"status":"ready","chunks":137}` only when the service is ready. If the key is missing or invalid, `/health` still returns HTTP 200 with `"status": "degraded"`, while `/health/ready` returns 503 and the Docker container is shown as `unhealthy`.

Interactive API docs: <http://localhost:8000/docs>

### Step 5 — Ask a fitness question

Windows PowerShell:

```powershell
$headers = @{ "Content-Type" = "application/json" }
$headers["Accept-Language"] = "en-US"
$headers["X-Measurement-System"] = "us-customary"
# If RAG_API_KEY is set in .env, uncomment the next line:
# $headers["X-API-Key"] = "your-rag-api-key"

$body = @{ question = "How do I squat with good form?" } | ConvertTo-Json

Invoke-RestMethod -Method Post `
  -Uri "http://localhost:8000/v1/ask" `
  -Headers $headers `
  -Body $body | ConvertTo-Json -Depth 6
```

Python:

```python
import httpx

response = httpx.post(
    "http://localhost:8000/v1/ask",
    json={"question": "How many sets per week should I do for hypertrophy?"},
    headers={
        "X-API-Key": "your-rag-api-key",
        "Accept-Language": "en-US",
        "X-Measurement-System": "us-customary",
    },  # omit X-API-Key if RAG_API_KEY is empty
    timeout=60,
)
print(response.status_code)
print(response.json())
```

curl (macOS / Linux / Git Bash):

```bash
curl -s http://localhost:8000/v1/ask \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-rag-api-key" \
  -H "Accept-Language: en-US" \
  -H "X-Measurement-System: us-customary" \
  -d '{"question":"How do I squat with good form?"}'
```

Abridged in-scope response:

```json
{
  "request_id": "b07df9fc49324996a9227176a7888c9d",
  "answer": "Brace your trunk, sit down between your hips, and keep the whole foot planted [1]. ...",
  "in_scope": true,
  "category": "exercise_technique",
  "sources": [
    {
      "index": 1,
      "title": "Squat Pattern: Technique, Depth, and Variations",
      "source": "01-squat-pattern.md",
      "section": "Setup and execution",
      "category": "exercise_technique",
      "score": 0.6123
    }
  ],
  "refusal_reason": null,
  "model": "gpt-5.4-mini",
  "usage": { "prompt_tokens": 812, "completion_tokens": 164, "total_tokens": 976 }
}
```

Out-of-scope response (HTTP 200, no sources, no model call for generation):

```json
{
  "request_id": "85002941f8dc4c71858c36a87b4a96fb",
  "answer": "I can only help with fitness and exercise topics — for example exercise technique, workout programming, sets and reps, cardio, mobility, warm-ups, and recovery from training. I can't help with that request.",
  "in_scope": false,
  "category": "out_of_scope",
  "sources": [],
  "refusal_reason": "out_of_scope",
  "model": null,
  "usage": null
}
```

Follow-up question with history:

```json
{
  "question": "How many sets per week?",
  "history": [
    { "role": "user", "content": "I want to build muscle." },
    { "role": "assistant", "content": "What equipment do you have available?" }
  ],
  "top_k": 4
}
```

The classifier uses the history to turn the follow-up into a standalone search query before retrieval.

---

## 6. API reference

Base URL: `http://localhost:8000` (change `HOST_PORT` in `.env` if needed).

| Method | Path | Auth | Purpose |
| --- | --- | --- | --- |
| `GET` | `/` | Public | Service name and links |
| `GET` | `/health` | Public | Always 200 while running; reports `ok` or `degraded` plus configuration/index summary |
| `GET` | `/health/ready` | Public | 200 `ready` only when the index and OpenAI config are usable; otherwise 503 |
| `POST` | `/v1/ask` | Optional API key | Ask a fitness/exercise question |
| `GET` | `/docs` | Public | Swagger UI (includes an **Authorize** button for `X-API-Key`) |
| `GET` | `/redoc` | Public | ReDoc |
| `GET` | `/openapi.json` | Public | OpenAPI schema |

### `POST /v1/ask` request body

| Field | Type | Required | Rules |
| --- | --- | --- | --- |
| `question` | string | Yes | 1–1500 characters after trimming whitespace |
| `history` | array | No | Up to 20 prior turns; each has `role` = `user` or `assistant` and `content` = 1–4000 characters |
| `top_k` | integer | No | 1–10; overrides `TOP_K` for this request |

### Regional request headers

| Header | Default | Supported values |
| --- | --- | --- |
| `Accept-Language` | `en-US` | English responses use US spelling and terminology; other responses follow the user's language |
| `X-Measurement-System` | `us-customary` | `us-customary` or `metric` |

The measurement-system header controls the default units in grounded answers.
Explicit unit requests in the user's question take precedence.

### Status codes

| Code | Meaning |
| --- | --- |
| `200` | Answer, out-of-scope refusal, or insufficient-context response. Check `in_scope` and `refusal_reason`. |
| `401` | `RAG_API_KEY` is configured and the request key is missing/invalid |
| `422` | Request validation error |
| `502` | Answer model call failed |
| `503` | OpenAI key/index not ready, scope classifier failed, or retrieval failed |

`refusal_reason` values: `null` (answered), `"out_of_scope"`, `"insufficient_context"`.

---

## 7. Configuration

All settings are environment variables (or lines in `.env`).

| Variable | Default | Notes |
| --- | --- | --- |
| `OPENAI_API_KEY` | — | **Required.** Never commit `.env`. |
| `OPENAI_MODEL` | `gpt-5.4-mini` | Answer model. Set to any chat model enabled for your OpenAI account that supports structured/tool calling. |
| `OPENAI_CLASSIFIER_MODEL` | blank | Blank reuses `OPENAI_MODEL`. |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Changing it triggers automatic reindexing. |
| `OPENAI_BASE_URL` | unset | Optional OpenAI-compatible endpoint/proxy. Included in the index fingerprint. |
| `REQUEST_TIMEOUT_SECONDS` | `60` | OpenAI request timeout |
| `MAX_RETRIES` | `1` | OpenAI client retries |
| `ANSWER_TEMPERATURE` | `0.2` | Answer generation temperature |
| `TOP_K` | `4` | Chunks retrieved per question |
| `MIN_RELEVANCE` | `0.25` | Minimum cosine similarity for a chunk to be used (0–1). Lower = more permissive. |
| `CHUNK_SIZE` | `900` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Chunk overlap; must be smaller than `CHUNK_SIZE` |
| `COLLECTION_NAME` | `fitness_kb` | Chroma collection name |
| `KNOWLEDGE_BASE_DIR` | `./knowledge_base` (Docker: `/app/knowledge_base`) | Markdown source folder |
| `CHROMA_DIR` | `./data/chroma` (Docker: `/app/data/chroma`) | Persistent index folder |
| `RAG_API_KEY` | blank | Blank disables API-key auth. Set a long random value for deployed use. |
| `CORS_ORIGINS` | blank | Comma-separated allowed origins, e.g. `https://app.example.com,http://localhost:3000` |
| `MAX_HISTORY_MESSAGES` | `8` | Most recent history turns sent to the models (`0` disables history) |
| `MAX_HISTORY_CHARS` | `6000` | Total history character budget |
| `LOG_LEVEL` | `INFO` | Application log level |
| `ENVIRONMENT` | `production` in `.env.example` | Shown in `/health` |
| `HOST_PORT` | `8000` | Docker Compose host port mapping (`HOST_PORT:8000` inside the container) |

After editing `.env`, recreate the container so the new environment is applied:

```powershell
docker compose up -d --force-recreate
```

---

## 8. Local development (without Docker)

From `fitness-rag/`:

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m pytest -q
```

```bash
# macOS / Linux
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pytest -q
```

Run the API locally:

```powershell
uvicorn app.main:app --reload --port 8000
```

Build the index from the terminal (requires `OPENAI_API_KEY`):

```powershell
python -m scripts.ingest
python -m scripts.ingest --force
```

Ask a question from the terminal:

```powershell
python -m scripts.query "How do I squat with good form?"
```

**The test suite is fully offline:** it uses deterministic fake embeddings/classifier/answer model while still exercising real LangChain chunking, a real Chroma index, the full RAG pipeline, and the FastAPI routes. You do not need an OpenAI key to run `pytest`.

---

## 9. Knowledge base and reindexing

Knowledge-base files are Markdown with YAML front matter and optional `##`/`###` headings:

```markdown
---
title: "Kettlebell Swing Basics"
category: "exercise_technique"
---
# Kettlebell Swing Basics

## Execution
...
```

- Put `.md` files under `knowledge_base/`.
- `category` is stored as metadata and shown in sources; suggested values match the classifier categories in `app/schemas.py`.
- Files are split on `##`/`###` headings and then into chunks of `CHUNK_SIZE` with `CHUNK_OVERLAP`.
- The index manifest is stored at `<CHROMA_DIR>/manifest.json` and records file hashes, chunking settings, embedding model, and collection name.
- On startup, the service computes a fingerprint. If anything changed (or the manifest/collection is missing), it rebuilds the collection automatically.

After editing files in `knowledge_base/`, rebuild and recreate the container:

```powershell
docker compose up -d --build --force-recreate
```

To force a rebuild manually without editing files (stop the API first so it cannot use a stale in-memory handle):

```powershell
docker compose stop fitness-rag
docker compose run --rm fitness-rag python -m scripts.ingest --force
docker compose start fitness-rag
```

If you change `OPENAI_EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `COLLECTION_NAME`, or `OPENAI_BASE_URL`, the next startup reindexes automatically.

The included 15 documents are starter content authored for this project. Review and expand them with your own vetted fitness content before production use.

---

## 10. Docker operations

```powershell
# Show status and health
docker compose ps

# Follow logs
docker compose logs -f fitness-rag

# Rebuild image after code/knowledge-base changes
docker compose up -d --build --force-recreate

# Stop and remove the container (keeps the index volume)
docker compose down

# Stop and delete everything, including the persisted index
docker compose down -v

# Rebuild the index inside a stopped-service one-off container
docker compose stop fitness-rag
docker compose run --rm fitness-rag python -m scripts.ingest --force
docker compose start fitness-rag
```

The index volume is named `higains_fitness_rag_data` and is mounted at `/app/data/chroma` in the container. The container runs as the non-root `app` user and uses a single Uvicorn worker by design (local embedded Chroma).

---

## 11. Verification performed

These checks were run while building this folder:

| Check | Result |
| --- | --- |
| Offline test suite (`python -m pytest -q`) | **29 passed** |
| Lint (`ruff check app scripts tests`) | **All checks passed** |
| `docker compose build` | **Succeeded** (`higains-fitness-rag:latest`) |
| Container without key: `/health` | HTTP 200, `status: "degraded"`, `detail: "OPENAI_API_KEY is not configured."` |
| Container without key: `/health/ready` and `/v1/ask` | HTTP 503 with clear detail |
| Full container run against a local mock OpenAI-compatible server | **Passed** |
| — Startup and index build | Container reached `healthy`; `15 documents, 137 chunks`; real LangChain + OpenAI SDK + Chroma path exercised |
| — API-key auth | Missing/wrong key → 401; `X-API-Key` and `Authorization: Bearer` → 200 |
| — In-scope question | HTTP 200, `in_scope: true`, answer with `[1]`, 4 scored sources, usage metadata |
| — Out-of-scope question | HTTP 200, static refusal, `refusal_reason: "out_of_scope"`, no sources; mock recorded **no generation call** |
| — Prompt-injection question | Refused by the scope gate; no generation call |
| — Follow-up with history | Accepted and retrieved using the classifier's standalone query |
| — Invalid request (`"   "`) | HTTP 422 |
| — Restart with persisted volume | Log: `Reusing fitness index: 15 documents, 137 chunks.`; mock embedding call count did not increase |
| Live OpenAI call | **Not run** — no real API key was available in the build environment |

### Your final check with a real key

After adding `OPENAI_API_KEY` to `.env` and starting the container:

```powershell
docker compose up -d --build
docker compose ps
docker compose logs --tail 30 fitness-rag
curl.exe http://localhost:8000/health
```

Then send one in-scope question, one out-of-scope question, and one medical/diagnosis question. The first question should return sourced fitness guidance; the other two should refuse. If the first question returns HTTP 503/502, check `docker compose logs fitness-rag` for the OpenAI error (invalid key, no model access, billing/quota, or network).

---

## 12. Production notes

- **Protect the API:** set `RAG_API_KEY` and put the service behind HTTPS (Nginx, Caddy, Traefik, or a cloud load balancer).
- **Restrict CORS:** set `CORS_ORIGINS` to your actual frontend origins rather than `*`.
- **Rate limit:** add rate limiting at the reverse proxy/API gateway (for example per IP and per API key) to control OpenAI spend.
- **Keep secrets server-side:** only this service should know `OPENAI_API_KEY`. Your HiGains backend calls this API; browsers should not call OpenAI directly.
- **Single worker:** local Chroma is embedded, and `uvicorn` runs one worker. Do not add `--workers N` or run multiple replicas against the same volume. For horizontal scaling, move to a Chroma server or another shared vector database and re-test concurrency.
- **Back up the volume:** the index can be rebuilt from `knowledge_base/` as long as `OPENAI_API_KEY` is available, so the source Markdown is the most important asset to version-control.
- **Prompt-injection defense in depth:** the scope gate, relevance threshold, and grounded prompt handle ordinary misuse well. For high-stakes or public-facing deployments, add provider moderation, output checks, abuse monitoring, and a feedback loop for misclassified questions.
- **Data handling:** questions, retrieved excerpts, and conversation history are sent to OpenAI. Application logs record request IDs, categories, hit counts, and latency, not full question text, but review your own logging and privacy obligations.
- **Model changes:** `gpt-5.4-mini` is the current default at build time. If your OpenAI account does not have access to it, set `OPENAI_MODEL` (and optionally `OPENAI_CLASSIFIER_MODEL`) to a model your account can use that supports structured outputs/tool calling, then restart.
- **Cost profile:** each in-scope question makes 3 API calls (scope classifier, query embedding, answer generation); an out-of-scope question makes 1 (scope classifier). The initial index build embeds ~137 chunks once and is then persisted.

---

## 13. Integrating with the HiGains backend later

1. Deploy this folder as its own service; keep it in its own container/host.
2. From the HiGains API, call `POST http://<fitness-rag-host>:8000/v1/ask` with the user's message and recent turns as `history`.
3. Store the returned `answer` and optionally `sources` / `request_id` in your conversation record.
4. Treat `in_scope: false` or `refusal_reason: "insufficient_context"` as normal assistant replies (HTTP 200), not transport errors.
5. Send the `X-API-Key` header from the backend using the shared `RAG_API_KEY`.
6. Scope enforcement happens inside this service, so other clients cannot bypass it by calling the API directly without hitting the same gate.

Example backend payload:

```json
{
  "question": "What about for beginners?",
  "history": [
    { "role": "user", "content": "How many sets per week should I do for hypertrophy?" },
    { "role": "assistant", "content": "Most intermediate lifters do well with 12–20 hard sets per muscle group per week [1]." }
  ],
  "top_k": 4
}
```

---

## 14. Troubleshooting

| Symptom | Likely cause / fix |
| --- | --- |
| `OPENAI_API_KEY is not configured.` | Put the real key in `.env` and run `docker compose up -d --force-recreate`. |
| Container is `unhealthy`, `/health` says `degraded` | Check `docker compose logs fitness-rag`. Usually invalid key, no access to the configured model, quota/billing, or network failure during first index build. |
| `401 Invalid or missing API key.` | Send `X-API-Key: <RAG_API_KEY>` or `Authorization: Bearer <RAG_API_KEY>`. Leave `RAG_API_KEY` blank to disable auth for local testing. |
| `503` detail mentions scope checker or retrieval | Transient OpenAI/Chroma error. Check logs and retry. |
| `502` detail mentions answer generator | Answer model call failed (rate limit, timeout, quota, network). Check logs. |
| Legitimate fitness question gets refused as out of scope | The classifier may be too strict for that phrasing. Review `app/prompts.py`, adjust the classifier instructions, and rebuild. Using a stronger `OPENAI_CLASSIFIER_MODEL` can also help. |
| Legitimate fitness question returns `insufficient_context` | The knowledge base may not cover it, or `MIN_RELEVANCE` is too high. Add relevant content, or lower `MIN_RELEVANCE` (for example `0.20`) and recreate the container. |
| Port 8000 is already in use | Set `HOST_PORT=8001` in `.env` and run `docker compose up -d --force-recreate`. |
| Need to start over with a clean index | `docker compose down -v`, then `docker compose up -d --build`. |
| `pytest` fails with missing modules | Install dev dependencies: `pip install -r requirements-dev.txt`. |

---

## 15. Known limitations

- Live OpenAI behavior (real model output quality, account model access, latency) was not exercised without a key; the complete request/response path was exercised against a local mock OpenAI-compatible server instead.
- The scope gate is LLM-based; unusual phrasing can occasionally be misclassified. The prompt and tests are easy to extend.
- The bundled knowledge base is a starter set of 15 documents, not a comprehensive clinical or coaching curriculum.
- No streaming, conversation persistence, user accounts, or rate limiting are built in; those belong in the calling backend/gateway or can be added as a next step.
- Embeddings and chat models are called synchronously in FastAPI worker threads; fine for low-to-moderate traffic with a single worker, but move to async calls/queues when you need higher concurrency.
