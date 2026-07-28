"""
Basic analytics (requirement 4.10): counts + most-queried documents,
computed directly from the relational tables (Document.query_count,
QueryLog) rather than the vector store, keeping analytics fast and
independent of ChromaDB.
"""
from sqlalchemy.orm import Session
from sqlalchemy import func

from app.db import models
from app.schemas.analytics import AnalyticsResponse, MostQueriedDocument
from app.services.vector_store import get_vector_store


def build_analytics(db: Session) -> AnalyticsResponse:
    total_documents = db.query(func.count(models.Document.id)).scalar() or 0
    total_chunks = db.query(func.count(models.Chunk.id)).scalar() or 0
    total_questions = db.query(func.count(models.QueryLog.id)).filter(models.QueryLog.mode == "qa").scalar() or 0

    try:
        total_embeddings = get_vector_store().count()
    except Exception:
        total_embeddings = total_chunks

    top_docs = (
        db.query(models.Document)
        .filter(models.Document.query_count > 0)
        .order_by(models.Document.query_count.desc())
        .limit(5)
        .all()
    )

    return AnalyticsResponse(
        total_documents=total_documents,
        total_chunks=total_chunks,
        total_embeddings=total_embeddings,
        total_questions_answered=total_questions,
        most_queried_documents=[
            MostQueriedDocument(document_id=d.id, document_name=d.name, query_count=d.query_count)
            for d in top_docs
        ],
    )
