from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db import models
from app.schemas.classify import ClassificationResult, ClassifyTextRequest
from app.services.classification_service import get_classification_service
from app.utils.exceptions import DocumentNotFoundError

router = APIRouter(prefix="/classify", tags=["TensorFlow Classification"])


@router.post("/text", response_model=ClassificationResult)
def classify_text(req: ClassifyTextRequest):
    result = get_classification_service().predict(req.text)
    return ClassificationResult(document_id="adhoc-text", **result)


@router.post("/document/{document_id}", response_model=ClassificationResult)
def classify_document(document_id: str, db: Session = Depends(get_db)):
    doc = db.query(models.Document).filter(models.Document.id == document_id).first()
    if not doc:
        raise DocumentNotFoundError(document_id)

    chunks = (
        db.query(models.Chunk)
        .filter(models.Chunk.document_id == document_id)
        .order_by(models.Chunk.chunk_index)
        .limit(5)
        .all()
    )
    sample_text = " ".join(c.text for c in chunks)[:3000]
    result = get_classification_service().predict(sample_text)

    doc.predicted_category = result["predicted_category"]
    doc.category_confidence = result["confidence"]
    db.commit()

    return ClassificationResult(document_id=document_id, **result)
