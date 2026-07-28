from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.qa import QARequest, QAResponse
from app.services.qa_service import answer_question

router = APIRouter(prefix="/qa", tags=["AI Question Answering"])


@router.post("/ask", response_model=QAResponse)
def ask(req: QARequest, db: Session = Depends(get_db)):
    return answer_question(db, req)
