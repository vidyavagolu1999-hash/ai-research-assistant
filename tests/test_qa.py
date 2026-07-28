"""Tests for QA, compare, summarize input validation (no live LLM calls)."""


def test_qa_on_empty_knowledge_base_is_not_answerable(client):
    r = client.post("/api/v1/qa/ask", json={"question": "What is RAG?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answerable"] is False
    assert "session_id" in body


def test_compare_requires_two_documents(client):
    r = client.post("/api/v1/compare", json={"document_ids": ["only-one-id"]})
    assert r.status_code in (400, 422, 500)


def test_summarize_missing_document_returns_404(client):
    r = client.post("/api/v1/summarize", json={"document_id": "does-not-exist"})
    assert r.status_code == 404


def test_analytics_shape(client):
    r = client.get("/api/v1/analytics")
    assert r.status_code == 200
    body = r.json()
    for key in ("total_documents", "total_chunks", "total_embeddings",
                "total_questions_answered", "most_queried_documents"):
        assert key in body
