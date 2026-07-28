from typing import List
from pydantic import BaseModel


class MostQueriedDocument(BaseModel):
    document_id: str
    document_name: str
    query_count: int


class AnalyticsResponse(BaseModel):
    total_documents: int
    total_chunks: int
    total_embeddings: int
    total_questions_answered: int
    most_queried_documents: List[MostQueriedDocument]
