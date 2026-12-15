import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from openai import OpenAIError
from app.index import DocumentIndex
from app.answer import answer

app = FastAPI(title="Enterprise RAG System")
index = DocumentIndex()

class Document(BaseModel):
    source: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=300000)

class Query(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    k: int = Field(default=5, ge=1, le=20)

def execute(fn, *args):
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(503, "Embedding provider not configured")
    try:
        return fn(*args)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (OpenAIError, RuntimeError):
        raise HTTPException(502, "Embedding operation failed")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/documents")
def ingest(body: Document):
    return execute(index.ingest, body.source, body.text)

@app.post("/search")
def search(body: Query):
    return {"results": execute(index.search, body.query, body.k)}

@app.post("/ask")
def ask(body: Query):
    return execute(answer, index, body.query, body.k)
