import numpy as np

def chunk_text(text: str, size: int = 180, overlap: int = 30) -> list[str]:
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")
    words = text.split()
    chunks = []
    for start in range(0, len(words), size - overlap):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks

def rank_vectors(query: list[float], vectors: list[list[float]], k: int = 5) -> list[tuple[int, float]]:
    if not vectors or k <= 0:
        return []
    q = np.asarray(query, dtype=float)
    matrix = np.asarray(vectors, dtype=float)
    if q.ndim != 1 or matrix.ndim != 2 or matrix.shape[1] != q.size or not np.isfinite(q).all() or not np.isfinite(matrix).all():
        raise ValueError("Invalid embedding dimensions or values")
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(q)
    scores = np.divide(matrix @ q, norms, out=np.full(len(matrix), -np.inf), where=norms > 0)
    return [(int(i), float(scores[i])) for i in np.argsort(-scores, kind="stable")[:k] if np.isfinite(scores[i])]
