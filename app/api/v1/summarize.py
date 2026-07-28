from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.summarize import SummarizeRequest, SummarizeResponse
from app.services.summarize_service import summarize_document

router = APIRouter(prefix="/summarize", tags=["Document Summarization"])


@router.post("", response_model=SummarizeResponse)
def summarize(req: SummarizeRequest, db: Session = Depends(get_db)):
    return summarize_document(db, req)
