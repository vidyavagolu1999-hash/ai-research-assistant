"""
Document summarization (requirement 4.6). Pulls a representative sample of
chunks (spread across the document, not just the first page) and asks the
LLM for structured, multi-format output which we parse into the response
schema (executive / technical / bullets / key takeaways).
"""
import json
from typing import List, Optional

from sqlalchemy.orm import Session

from app.db import models
from app.schemas.summarize import SummarizeRequest, SummarizeResponse
from app.services.llm_client import get_llm_client
from app.utils.exceptions import DocumentNotFoundError, DocumentNotProcessedError

SYSTEM_PROMPT = """You summarize technical/research documents. Respond ONLY with valid JSON
(no markdown fences, no preamble) matching exactly this schema:
{
  "executive_summary": "2-4 sentence high-level summary for a non-technical stakeholder",
  "technical_summary": "a denser paragraph covering methodology, data, and results for a technical reader",
  "bullet_point_summary": ["bullet 1", "bullet 2", "..."],
  "key_takeaways": ["takeaway 1", "takeaway 2", "..."]
}"""


def _sample_document_text(db: Session, document_id: str, max_chunks: int = 25) -> str:
    chunks = (
        db.query(models.Chunk)
        .filter(models.Chunk.document_id == document_id)
        .order_by(models.Chunk.chunk_index)
        .all()
    )
    if not chunks:
        return ""
    if len(chunks) <= max_chunks:
        sampled = chunks
    else:
        step = max(1, len(chunks) // max_chunks)
        sampled = chunks[::step][:max_chunks]
    return "\n\n".join(c.text for c in sampled)


def summarize_document(db: Session, req: SummarizeRequest) -> SummarizeResponse:
    doc = db.query(models.Document).filter(models.Document.id == req.document_id).first()
    if not doc:
        raise DocumentNotFoundError(req.document_id)
    if doc.processing_status != models.ProcessingStatus.COMPLETED:
        raise DocumentNotProcessedError(req.document_id)

    text = _sample_document_text(db, req.document_id)
    user_prompt = f"Document: {doc.name}\n\nContent excerpts:\n{text}\n\nReturn the JSON summary now."

    raw = get_llm_client().complete(SYSTEM_PROMPT, user_prompt, max_tokens=1200)

    try:
        cleaned = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(cleaned)
    except Exception:
        # Graceful fallback: return the raw text as the executive summary rather than erroring out
        parsed = {
            "executive_summary": raw.strip(),
            "technical_summary": None,
            "bullet_point_summary": None,
            "key_takeaways": None,
        }

    log = models.QueryLog(query_text="summarize", mode="summarize", document_ids=req.document_id)
    db.add(log)
    db.commit()

    return SummarizeResponse(
        document_id=req.document_id,
        executive_summary=parsed.get("executive_summary"),
        technical_summary=parsed.get("technical_summary"),
        bullet_point_summary=parsed.get("bullet_point_summary"),
        key_takeaways=parsed.get("key_takeaways"),
    )
