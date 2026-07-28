"""
Conversation memory (requirement 4.8).

Approach: rather than relying purely on an LLM to resolve pronouns like
"its" across a long raw history (expensive + brittle), we track the
*last actively discussed document(s)* per session explicitly. If a new
question doesn't name a document but the session has a "last active
document", we scope retrieval to that document — this deterministically
resolves "What are its limitations?" -> the previously discussed paper.

We also pass the last few turns of chat history to the LLM as context so
it can resolve subtler references and keep a coherent conversational tone.
"""
from typing import List, Optional

from sqlalchemy.orm import Session

from app.db import models


def get_or_create_session(db: Session, session_id: Optional[str]) -> models.ChatSession:
    if session_id:
        session = db.query(models.ChatSession).filter(models.ChatSession.id == session_id).first()
        if session:
            return session
    session = models.ChatSession()
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def resolve_document_scope(
    db: Session, session: models.ChatSession, requested_document_ids: Optional[List[str]]
) -> Optional[List[str]]:
    if requested_document_ids:
        return requested_document_ids
    if session.last_active_document_id:
        return [session.last_active_document_id]
    return None  # search across all documents


def record_turn(
    db: Session,
    session: models.ChatSession,
    role: str,
    content: str,
    referenced_document_ids: Optional[List[str]] = None,
) -> None:
    msg = models.ChatMessage(
        session_id=session.id,
        role=role,
        content=content,
        referenced_document_ids=",".join(referenced_document_ids) if referenced_document_ids else None,
    )
    db.add(msg)
    if referenced_document_ids:
        session.last_active_document_id = referenced_document_ids[0]
    db.commit()


def get_recent_history(db: Session, session: models.ChatSession, limit: int = 6) -> List[models.ChatMessage]:
    return (
        db.query(models.ChatMessage)
        .filter(models.ChatMessage.session_id == session.id)
        .order_by(models.ChatMessage.created_at.desc())
        .limit(limit)
        .all()[::-1]
    )
