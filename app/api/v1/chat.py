from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.chat import ChatSessionOut
from app.services.memory_service import get_or_create_session

router = APIRouter(prefix="/chat", tags=["Conversation Sessions"])


@router.post("/session", response_model=ChatSessionOut)
def create_session(db: Session = Depends(get_db)):
    """Explicitly start a new conversation session. Optional — QA will also
    auto-create one if session_id is omitted on the first /qa/ask call."""
    session = get_or_create_session(db, None)
    return session
