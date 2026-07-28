from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.compare import CompareRequest, CompareResponse
from app.services.compare_service import compare_documents
from app.utils.exceptions import AppException

router = APIRouter(prefix="/compare", tags=["Document Comparison"])


@router.post("", response_model=CompareResponse)
def compare(req: CompareRequest, db: Session = Depends(get_db)):
    try:
        return compare_documents(db, req)
    except ValueError as e:
        raise AppException(str(e), status_code=400)
