import os
from dataclasses import dataclass
from threading import RLock
from uuid import uuid4
from openai import OpenAI
from app.retrieval import chunk_text, rank_vectors

@dataclass(frozen=True)
class Chunk:
    document_id: str
    source: str
    position: int
    text: str
    vector: list[float]

class DocumentIndex:
    def __init__(self):
        self._chunks: list[Chunk] = []
        self._lock = RLock()
        self.model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    def embed(self, texts: list[str]) -> list[list[float]]:
        client = OpenAI(timeout=30, max_retries=1)
        vectors = []
        for start in range(0, len(texts), 64):
            response = client.embeddings.create(model=self.model, input=texts[start:start+64])
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda item: item.index))
        if len(vectors) != len(texts):
            raise RuntimeError("Embedding count mismatch")
        return vectors

    def ingest(self, source: str, text: str) -> dict:
        parts = chunk_text(text)
        if not parts or len(parts) > 500:
            raise ValueError("Document must contain 1 to 500 chunks")
        vectors = self.embed(parts)
        document_id = str(uuid4())
        with self._lock:
            if len(self._chunks) + len(parts) > 10000:
                raise ValueError("Index capacity exceeded")
            self._chunks.extend(Chunk(document_id, source, i, part, vector) for i, (part, vector) in enumerate(zip(parts, vectors)))
        return {"document_id": document_id, "chunks": len(parts)}

    def search(self, query: str, k: int = 5) -> list[dict]:
        with self._lock:
            chunks = list(self._chunks)
        if not chunks:
            return []
        vector = self.embed([query])[0]
        return [{"document_id": chunks[i].document_id, "source": chunks[i].source, "position": chunks[i].position, "text": chunks[i].text, "score": score} for i, score in rank_vectors(vector, [c.vector for c in chunks], k)]
