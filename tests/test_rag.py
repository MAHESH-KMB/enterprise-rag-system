from unittest.mock import patch
from types import SimpleNamespace
from app.retrieval import chunk_text, rank_vectors
from app.index import DocumentIndex
from app.answer import answer, rerank
from fastapi.testclient import TestClient
from app.main import app

def test_chunks():
    assert chunk_text("a b c d e", 3, 1) == ["a b c", "c d e"]

def test_vectors():
    assert rank_vectors([1,0], [[0,1],[1,0]], 1)[0][0] == 1

def test_index():
    index = DocumentIndex()
    with patch.object(index, "embed", side_effect=lambda texts: [[1,0] for _ in texts]):
        doc = index.ingest("policy", "Refunds take seven days")
        assert index.search("refund")[0]["document_id"] == doc["document_id"]

def test_rerank():
    hits = [{"text":"unrelated", "score":0.8}, {"text":"refund policy", "score":0.7}]
    assert rerank("refund policy", hits, 1)[0]["text"] == "refund policy"

def test_empty_answer():
    assert answer(DocumentIndex(), "unknown", 5)["sources"] == []

def test_citations():
    index = DocumentIndex()
    hit = {"text":"Refunds take seven days", "score":0.9, "source":"policy"}
    with patch.object(index, "search", return_value=[hit]), patch("app.answer.OpenAI") as client:
        client.return_value.responses.create.return_value = SimpleNamespace(output_text="Seven days [1]")
        assert answer(index, "refund", 1)["sources"][0]["source"] == "policy"
        client.return_value.responses.create.return_value = SimpleNamespace(output_text="Seven days [9]")
        assert answer(index, "refund", 1)["sources"] == []

def test_health():
    assert TestClient(app).get("/health").json() == {"status":"ok"}
