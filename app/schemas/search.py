from typing import List, Optional
from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str
    document_ids: Optional[List[str]] = None
    mode: str = Field(default="semantic", pattern="^(keyword|semantic|hybrid)$")
    top_k: Optional[int] = None


class SearchResultItem(BaseModel):
    document_id: str
    document_name: str
    page_number: Optional[int]
    chunk_index: int
    text: str
    score: float


class SearchResponse(BaseModel):
    query: str
    mode: str
    results: List[SearchResultItem]
