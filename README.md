# Enterprise RAG System

Document intelligence prototype with evidence-based question answering and traceable citations.

![CI](https://github.com/MAHESH-KMB/enterprise-rag-system/actions/workflows/ci.yml/badge.svg)

## Architecture

```mermaid
flowchart TD
 UI[React dashboard] --> API[FastAPI]
 API --> C[Text chunking]
 C --> E[OpenAI embeddings]
 E --> I[In-memory vector index]
 API --> Q[Query embedding]
 Q --> S[Cosine retrieval]
 I --> S
 S --> R[Keyword and semantic reranking]
 R --> G[OpenAI answer generation]
 G --> V[Citation reference validation]
 V --> UI
```

## Features

Text ingestion, overlapping chunks, batched embeddings, cosine retrieval, weighted keyword reranking, evidence-conditioned answers, insufficient-information fallback and expandable citations.

Stack: Python, FastAPI, NumPy, OpenAI SDK, React, TypeScript, Vite, NGINX, Docker and GitHub Actions.

## Quick start

Set your API key locally (never commit it).

```bash
export OPENAI_API_KEY="your-key"
docker compose up --build
```

PowerShell: use `$env:OPENAI_API_KEY = "your-key"` instead. Open http://localhost:8080.

## Local development

```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```

In another terminal run `cd frontend`, `npm install`, then `npm run dev`.

## API examples

```bash
curl -X POST http://localhost:8000/documents -H 'Content-Type: application/json' -d '{"source":"Refund policy","text":"Refunds take seven days."}'
curl -X POST http://localhost:8000/ask -H 'Content-Type: application/json' -d '{"query":"How long do refunds take?","k":5}'
```

API documentation: http://localhost:8000/docs. Other endpoints: GET /health and POST /search.

## Validation

Initial CI passed backend tests and frontend build. Seven automated tests cover chunking, vector retrieval, indexing, reranking, empty evidence, citation references and health. Model-dependent tests use mocks.

```bash
pip install pytest httpx
python -m pytest -q
```

## Limitations and roadmap

Prototype only. Plain-text ingestion and in-memory storage; no PDF parsing or persistent vector database. Keyword reranking operates on vector candidates, not an independent lexical index. Citation reference checks do not prove factual entailment. Live model execution, Docker runtime and quantitative RAG evaluation remain unverified. Future work: persistent storage, independent lexical retrieval, access control and evaluation datasets for recall, groundedness and latency.
