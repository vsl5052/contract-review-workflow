# Contract Review Workflow

Clause-level contract risk review service built with LlamaIndex, LangChain, and LangGraph. It parses NDA/MSA documents and internal legal playbooks into table-preserving chunks, retrieves matching policy rules with hybrid BM25 + ChromaDB ranking, loops automatically when high-risk findings lack citations, and pauses at a human-in-the-loop checkpoint before emitting a structured risk report.

## Architecture

```text
  Contract (.md/.pdf) ──▶ LlamaIndex Clause & Table Parser
                                │
                                ▼
  Playbook (.md/.pdf) ──▶ Hybrid Policy Retriever (BM25 0.45 + ChromaDB 0.55 via RRF)
                                │
                                ▼
                     LangGraph StateGraph
            extract_clauses ─▶ retrieve_policy ─▶ assess_risk
                                     ▲                 │
                                     └─ missing cites ─┤ (up to max_revision_loops)
                                                       ▼
                                                human_approval (interrupt)
                                                       │
                                                       ▼
                                                finalize_report
                                │
                                ▼
                   SQLite / PostgreSQL Checkpointer
```

## Setup

Requires Python 3.12 and `uv`.

```bash
uv sync --dev
cp .env.example .env
```

Default provider configuration uses Gemini (`LLM_PROVIDER=gemini`, `GEMINI_MODEL=gemini-2.5-flash`). Supported values for `LLM_PROVIDER` in `.env`:

- `gemini`: requires `GOOGLE_API_KEY`
- `openai`: requires `OPENAI_API_KEY` (default `OPENAI_MODEL=gpt-4o-mini`)
- `ollama`: local server via `OLLAMA_BASE_URL` and `OLLAMA_MODEL`
- `mock`: deterministic offline rule-based assessor for local testing and CI

For PostgreSQL checkpointing instead of the default local SQLite file (`sqlite:///./data/checkpoints.db`):

```bash
uv sync --extra postgres
docker compose up -d
# Update DATABASE_URL=postgresql://crw:crw_dev_password@localhost:5432/contract_review in .env
```

## CLI Usage

```bash
# 1. Index playbook rules and threshold matrices into ChromaDB
uv run crw ingest-policies fixtures/policies/legal_review_playbook.md

# 2. Query policy citations directly
uv run crw query-policy "uncapped consequential damages" --top-k 3

# 3. Run contract review until human-approval checkpoint (use --provider mock offline)
uv run crw review fixtures/contracts/sample_vendor_msa.md --thread-id msa-1 --provider mock

# 4. Resume checkpointed run with sign-off and optional risk overrides
uv run crw approve msa-1 --reviewer "Legal Counsel" --override CL-2=medium --provider mock
```

## FastAPI Service

Start the API locally:

```bash
uv run uvicorn contract_review.api:app --reload
```

Example workflow against the running service:

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"policy_path": "fixtures/policies/legal_review_playbook.md"}'

curl -X POST http://localhost:8000/reviews \
  -H "Content-Type: application/json" \
  -d '{"contract_path": "fixtures/contracts/sample_vendor_msa.md", "thread_id": "msa-api-1"}'

curl -X POST http://localhost:8000/reviews/msa-api-1/approve \
  -H "Content-Type: application/json" \
  -d '{"reviewer": "Legal Counsel", "approved": true, "overridden_risk_levels": {"CL-2": "medium"}}'
```

## Development Checks

```bash
uv run ruff check .
uv run pytest -v
```
