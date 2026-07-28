from typing import List

from fastapi import APIRouter, Depends, UploadFile, File, BackgroundTasks
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.document import DocumentOut, DocumentUploadResponse
from app.services import document_service

router = APIRouter(prefix="/documents", tags=["Document Management"])


@router.post("/upload", response_model=DocumentUploadResponse, status_code=201)
def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Upload a PDF. Processing (extract -> chunk -> embed -> index) runs
    in the background; poll GET /documents/{id} for processing_status."""
    file_path = document_service.save_upload(file)
    doc = document_service.create_document_record(db, name=file.filename, file_path=file_path)
    background_tasks.add_task(document_service.process_document_background, doc.id)
    return DocumentUploadResponse(document=DocumentOut.model_validate(doc), message="Upload received, processing started")


@router.get("", response_model=List[DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    return document_service.list_documents(db)


@router.get("/{document_id}", response_model=DocumentOut)
def get_document(document_id: str, db: Session = Depends(get_db)):
    return document_service.get_document(db, document_id)


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: str, db: Session = Depends(get_db)):
    document_service.delete_document(db, document_id)


@router.post("/{document_id}/reprocess", response_model=DocumentOut)
def reprocess_document(document_id: str, db: Session = Depends(get_db)):
    document_service.get_document(db, document_id)  # 404 if missing
    return document_service.process_document(db, document_id)
