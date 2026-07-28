"""
ORM models. Kept intentionally small: Document metadata, Chunks (for keyword
search + audit trail), ChatSession/ChatMessage (conversation memory), and
QueryLog (analytics: most-queried documents, total questions answered).
"""
import enum
import uuid
from datetime import datetime

from sqlalchemy import Column, String, Integer, DateTime, Enum, Text, ForeignKey, Float
from sqlalchemy.orm import relationship

from app.db.database import Base


def gen_uuid() -> str:
    return str(uuid.uuid4())


class ProcessingStatus(str, enum.Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Document(Base):
    __tablename__ = "documents"

    id = Column(String, primary_key=True, default=gen_uuid)
    name = Column(String, nullable=False)
    file_path = Column(String, nullable=False)
    upload_timestamp = Column(DateTime, default=datetime.utcnow)
    total_pages = Column(Integer, default=0)
    total_chunks = Column(Integer, default=0)
    processing_status = Column(Enum(ProcessingStatus), default=ProcessingStatus.PENDING)
    error_message = Column(Text, nullable=True)

    predicted_category = Column(String, nullable=True)
    category_confidence = Column(Float, nullable=True)

    query_count = Column(Integer, default=0)  # incremented whenever cited by an answer

    chunks = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")


class Chunk(Base):
    __tablename__ = "chunks"

    id = Column(String, primary_key=True, default=gen_uuid)
    document_id = Column(String, ForeignKey("documents.id"), nullable=False)
    chunk_index = Column(Integer, nullable=False)
    page_number = Column(Integer, nullable=True)
    text = Column(Text, nullable=False)
    char_count = Column(Integer, default=0)

    document = relationship("Document", back_populates="chunks")


class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id = Column(String, primary_key=True, default=gen_uuid)
    created_at = Column(DateTime, default=datetime.utcnow)
    last_active_document_id = Column(String, nullable=True)  # for coreference ("its limitations")

    messages = relationship("ChatMessage", back_populates="session", cascade="all, delete-orphan")


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id = Column(String, primary_key=True, default=gen_uuid)
    session_id = Column(String, ForeignKey("chat_sessions.id"), nullable=False)
    role = Column(String, nullable=False)  # "user" | "assistant"
    content = Column(Text, nullable=False)
    referenced_document_ids = Column(Text, nullable=True)  # comma-separated
    created_at = Column(DateTime, default=datetime.utcnow)

    session = relationship("ChatSession", back_populates="messages")


class QueryLog(Base):
    """Every QA / search call, used for analytics."""
    __tablename__ = "query_logs"

    id = Column(String, primary_key=True, default=gen_uuid)
    query_text = Column(Text, nullable=False)
    mode = Column(String, default="semantic")  # keyword | semantic | hybrid | qa | compare | summarize
    document_ids = Column(Text, nullable=True)  # comma-separated, documents touched
    created_at = Column(DateTime, default=datetime.utcnow)
