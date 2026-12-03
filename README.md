# Gemini RAG Agent

Corrective RAG assistant built with Gemini, LangGraph, pgvector, LangSmith and LangServe.

```
rewrite -> retrieve -> grade --(relevant docs)--> generate -> END
   ^                     |
   '---(none relevant, retries left)
```

| Piece | Tool |
|---|---|
| LLM + embeddings | Gemini via `langchain-google-genai` |
| Vector store | pgvector (Postgres 16) |
| Orchestration | LangGraph (rewrite, retrieve, grade, generate with a retry loop) |
| Tracing + evals | LangSmith (dataset + LLM-as-judge evaluators) |
| Serving | LangServe on FastAPI |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add GOOGLE_API_KEY and LANGSMITH_API_KEY
docker compose up -d        # Postgres + pgvector
python -m app.ingest        # chunk data/*.md and embed into pgvector
```

## Run

```bash
python -m app.graph "Why use hybrid search?"      # CLI
uvicorn app.server:app --reload                   # API, playground at /rag/playground
python -m eval.run_eval                           # LangSmith experiment
```

API call:

```bash
curl -X POST localhost:8000/rag/invoke -H 'content-type: application/json' \
  -d '{"input": {"question": "Which pgvector index is recommended?"}}'
```

## Evaluation

`eval/run_eval.py` scores each run on correctness (vs reference), faithfulness
(answer vs retrieved context) and answer relevance. The last dataset row is an
out-of-scope question to check that the agent declines instead of hallucinating.
Change chunk size, TOP_K or prompts and re-run to compare experiments in LangSmith.

## Extend it

1. Swap `data/` for your own markdown docs and update `eval/dataset.json`.
2. Add hybrid search (pgvector + Postgres full-text) and a reranker.
3. Compare against a LlamaIndex version of the retriever.
4. Try Pinecone or Vertex Vector Search behind the same `get_vectorstore()`.
5. Add a router node so out-of-scope questions skip retrieval.

## Notes

- Model names are set in `.env`; update them if Google retires a model.
- LangServe is in maintenance mode upstream, but it is still widely listed in job
  descriptions. LangGraph Platform is the newer serving route.
