from typing import List, Optional
from pydantic import BaseModel, Field


class RetrievedChunk(BaseModel):
    document_id: str
    document_name: str
    page_number: Optional[int]
    chunk_index: int
    text: str
    score: float


class QARequest(BaseModel):
    question: str
    document_ids: Optional[List[str]] = Field(
        default=None, description="Restrict search to these document ids; omit to search all"
    )
    session_id: Optional[str] = Field(default=None, description="For conversation memory / coreference")
    top_k: Optional[int] = None
    search_mode: str = Field(default="semantic", pattern="^(keyword|semantic|hybrid)$")


class QAResponse(BaseModel):
    answer: str
    source_documents: List[str]
    page_numbers: List[int]
    retrieved_context: List[RetrievedChunk]
    confidence_score: Optional[float] = None
    session_id: str
    answerable: bool
