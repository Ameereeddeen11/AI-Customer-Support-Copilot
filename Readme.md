# Customer Support Copilot

A production-ready AI customer support service for e-commerce built with **FastAPI**, **ChromaDB**, **SQLite**, and a bounded **tool-calling agent** supporting **Ollama**, **OpenAI**, and **Azure OpenAI**.

## Key Capabilities

- **Unified RAG + Agentic Tool Calling:** `POST /ask` runs a bounded `SupportAgent` that combines cosine-similarity RAG over the product catalog & FAQ knowledge base with structured SQLite order status lookups (`find_order_status`) and on-demand knowledge search (`search_knowledge_base`).
- **Multi-Provider LLM Layer:** Switch cleanly between `ollama`, `openai`, and `azure_openai` via environment variables (`pydantic-settings`), with timeouts, exponential-backoff retries, and `SecretStr` credential protection.
- **Layered Anti-Hallucination Guardrails:** Chunk-level cosine similarity filtering (`SIMILARITY_THRESHOLD`), XML-delimited context grounding, low sampling temperature, and a deterministic fallback refusal when queries are out of scope.
- **Production Readiness & Observability:** FastAPI `lifespan` startup/auto-indexing, `GET /health` dependency checks (ChromaDB + SQLite), `X-Request-ID` correlation middleware, structured JSON logging (latency, tools called, retrieval scores, fallbacks), global exception handlers, non-root Docker image, and GitHub Actions CI.

## Architecture

```mermaid
flowchart TD
    U[Customer Question] --> API["FastAPI POST /ask + Request ID"]
    API --> RAG["RAGService: Cosine Search & Threshold Filter"]
    RAG --> AG["SupportAgent (Bounded Loop: max_agent_steps)"]
    AG --> LLM["Multi-Provider LLMClient (Ollama / OpenAI / Azure OpenAI)"]
    LLM -- Tool Call --> VAL["Pydantic Arg Validation + Circuit Breaker"]
    VAL --> ORD["find_order_status (SQLite, Masked PII)"]
    VAL --> KB["search_knowledge_base (ChromaDB)"]
    ORD --> AG
    KB --> AG
    LLM -- Final Answer --> GUARD{"Grounded in Context or Tool?"}
    GUARD -- No --> REF["Safe Refusal Fallback"]
    GUARD -- Yes --> RESP["Structured JSON Response + Latency & Sources"]
    REF --> RESP
```

## Project Structure

```text
CustomerSupportCopilot/
├── .github/workflows/ci.yml   # Ruff, Mypy, Pytest, Eval & Docker CI
├── .env.example               # Environment variable template
├── data/
│   └── catalog.py             # Typed product catalog & FAQ documents
├── evals/
│   ├── dataset.json           # 18-case RAG, tool-calling & OOS dataset
│   └── run_eval.py            # Evaluation harness & metrics reporter
├── src/
│   ├── agent.py               # Bounded SupportAgent loop & guardrails
│   ├── config.py              # pydantic-settings configuration
│   ├── exceptions.py          # Domain exception hierarchy
│   ├── index_data.py          # Chunking & cosine ChromaDB indexer
│   ├── llm.py                 # Ollama / OpenAI / Azure OpenAI clients + retries
│   ├── logging_utils.py       # JSON structured logger + request_id context
│   ├── main.py                # FastAPI app, lifespan, /health, /ask, handlers
│   ├── order_db.py            # SQLite orders initialization & health check
│   ├── rag_query.py           # Lazy SentenceTransformer & cosine RAGService
│   ├── schemas.py             # FastAPI request/response Pydantic models
│   └── tools.py               # Validated tool schemas & order lookup
├── tests/                     # Deterministic unit & API integration tests
├── Dockerfile                 # Non-root Python 3.12-slim container
├── docker-compose.yaml        # Persistent ChromaDB & HF cache volumes
├── pyproject.toml             # Ruff, Mypy (strict), and Pytest config
└── requirements.txt           # Direct runtime dependencies
```

## Configuration & Switching LLM Providers

Copy `.env.example` to `.env` and select the desired provider:

```bash
cp .env.example .env
```

### 1. Ollama (Local Default)
```env
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:14b
OLLAMA_HOST=http://localhost:11434
```

### 2. OpenAI
```env
LLM_PROVIDER=openai
LLM_MODEL=gpt-4o-mini
OPENAI_API_KEY=sk-...
```

### 3. Azure OpenAI
```env
LLM_PROVIDER=azure_openai
AZURE_OPENAI_API_KEY=...
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=your-deployment-name
AZURE_OPENAI_API_VERSION=2024-10-21
```

## Running Locally & with Docker

```bash
# 1. Initialize orders DB and index catalog into ChromaDB
python -m src.order_db
python -m src.index_data

# 2. Run the FastAPI server
uvicorn src.main:app --host 0.0.0.0 --port 8000

# Or run via Docker Compose
docker compose up --build
```

Verify health and ask a question:

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Jaký je stav objednávky ORD-1001 a jak dlouho trvá doručení?"}'
```

## Testing, Linting & Type Checking

All tests run deterministically without requiring a running Ollama instance or paid API keys:

```bash
pytest -v
ruff check .
ruff format --check .
mypy src data tests evals
```

## Evaluation Suite

`evals/dataset.json` contains 18 test cases spanning product/FAQ RAG, order status tool-calling, combined queries, and out-of-scope hallucination traps:

```bash
# Offline evaluation using real SentenceTransformer + ChromaDB + SQLite + deterministic mock LLM
python -m evals.run_eval --provider mock

# Live evaluation against Ollama, OpenAI, or Azure OpenAI
python -m evals.run_eval --provider ollama
python -m evals.run_eval --provider azure_openai --output evals/latest_report.json
```
