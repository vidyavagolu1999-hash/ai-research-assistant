"""
Orchestrates the document processing pipeline (requirement 4.2):
  1. Text extraction (pdf_extractor)
  2. Data cleaning (done inside chunking._clean_text)
  3. Intelligent chunking (chunking.chunk_document)
  4. Embedding generation (embedding_service)
  5. Vector DB indexing (vector_store)

Also owns document CRUD (upload, list, delete, reprocess).
"""
import os
import shutil
import uuid
from typing import List, Optional

from fastapi import UploadFile
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db import models
from app.services.pdf_extractor import extract_pages, get_page_count
from app.services.chunking import chunk_document
from app.services.embedding_service import get_embedding_service
from app.services.vector_store import get_vector_store
from app.services.classification_service import get_classification_service
from app.utils.exceptions import DocumentNotFoundError, InvalidFileTypeError
from app.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


def save_upload(file: UploadFile) -> str:
    if not file.filename.lower().endswith(".pdf"):
        raise InvalidFileTypeError(file.filename)
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    dest_name = f"{uuid.uuid4()}_{file.filename}"
    dest_path = os.path.join(settings.UPLOAD_DIR, dest_name)
    with open(dest_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return dest_path


def create_document_record(db: Session, name: str, file_path: str) -> models.Document:
    doc = models.Document(
        name=name,
        file_path=file_path,
        total_pages=get_page_count(file_path),
        processing_status=models.ProcessingStatus.PENDING,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc


def process_document(db: Session, document_id: str) -> models.Document:
    """Runs the full pipeline synchronously. In production this would be
    dispatched to a background worker (Celery/RQ) — see README limitations."""
    doc = db.query(models.Document).filter(models.Document.id == document_id).first()
    if not doc:
        raise DocumentNotFoundError(document_id)

    try:
        doc.processing_status = models.ProcessingStatus.PROCESSING
        db.commit()

        # 1. Extract
        pages = extract_pages(doc.file_path)
        doc.total_pages = len(pages) or doc.total_pages

        # 2 + 3. Clean + chunk
        text_chunks = chunk_document(pages)
        if not text_chunks:
            raise ValueError("No extractable text found in PDF (possibly a scanned/image-only PDF)")

        # Remove any previously indexed chunks (idempotent reprocessing)
        db.query(models.Chunk).filter(models.Chunk.document_id == doc.id).delete()
        get_vector_store().delete_by_document(doc.id)

        chunk_records = []
        for tc in text_chunks:
            chunk_records.append(models.Chunk(
                document_id=doc.id,
                chunk_index=tc.chunk_index,
                page_number=tc.page_number,
                text=tc.text,
                char_count=len(tc.text),
            ))
        db.add_all(chunk_records)
        db.commit()

        # 4. Embed
        embedder = get_embedding_service()
        texts = [c.text for c in chunk_records]
        vectors = embedder.embed_texts(texts)

        # 5. Index in vector DB
        get_vector_store().upsert_chunks(
            ids=[c.id for c in chunk_records],
            embeddings=vectors,
            documents=texts,
            metadatas=[{
                "document_id": doc.id,
                "document_name": doc.name,
                "page_number": c.page_number,
                "chunk_index": c.chunk_index,
            } for c in chunk_records],
        )

        doc.total_chunks = len(chunk_records)
        doc.processing_status = models.ProcessingStatus.COMPLETED
        doc.error_message = None

        # Bonus: auto-classify on ingest (requirement 4.7 "automatically classify newly uploaded documents")
        try:
            sample_text = " ".join(texts[:5])[:3000]
            result = get_classification_service().predict(sample_text)
            doc.predicted_category = result["predicted_category"]
            doc.category_confidence = result["confidence"]
        except Exception as classify_err:
            logger.warning("Auto-classification skipped for {}: {}", doc.id, classify_err)

        db.commit()
        db.refresh(doc)
        logger.info("Document {} processed: {} chunks", doc.id, doc.total_chunks)
    except Exception as e:
        logger.exception("Processing failed for document {}", document_id)
        doc.processing_status = models.ProcessingStatus.FAILED
        doc.error_message = str(e)
        db.commit()
        db.refresh(doc)
    return doc


def process_document_background(document_id: str) -> None:
    """Entry point for BackgroundTasks: request-scoped sessions are closed
    by the time the background task runs, so this opens its own session
    rather than reusing (a now-closed) request session."""
    from app.db.database import SessionLocal
    db = SessionLocal()
    try:
        process_document(db, document_id)
    finally:
        db.close()


def list_documents(db: Session) -> List[models.Document]:
    return db.query(models.Document).order_by(models.Document.upload_timestamp.desc()).all()


def get_document(db: Session, document_id: str) -> models.Document:
    doc = db.query(models.Document).filter(models.Document.id == document_id).first()
    if not doc:
        raise DocumentNotFoundError(document_id)
    return doc


def delete_document(db: Session, document_id: str) -> None:
    doc = get_document(db, document_id)
    get_vector_store().delete_by_document(document_id)
    if os.path.exists(doc.file_path):
        os.remove(doc.file_path)
    db.delete(doc)
    db.commit()


def increment_query_count(db: Session, document_ids: List[str]) -> None:
    if not document_ids:
        return
    db.query(models.Document).filter(models.Document.id.in_(document_ids)).update(
        {models.Document.query_count: models.Document.query_count + 1}, synchronize_session=False
    )
    db.commit()
