"""Tests for document management endpoints (list/get/delete + validation)."""


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "healthy"


def test_list_documents_empty(client):
    r = client.get("/api/v1/documents")
    assert r.status_code == 200
    assert r.json() == []


def test_get_nonexistent_document_returns_404(client):
    r = client.get("/api/v1/documents/does-not-exist")
    assert r.status_code == 404


def test_upload_rejects_non_pdf(client):
    r = client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert r.status_code == 415


def test_upload_accepts_pdf(client):
    with open("sample_documents/sample_ai_overview.pdf", "rb") as f:
        r = client.post(
            "/api/v1/documents/upload",
            files={"file": ("sample_ai_overview.pdf", f, "application/pdf")},
        )
    assert r.status_code == 201
    body = r.json()
    assert body["document"]["name"] == "sample_ai_overview.pdf"
    assert body["document"]["processing_status"] in ("pending", "processing", "completed")
