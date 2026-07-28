from typing import List
from pydantic import BaseModel


class CompareRequest(BaseModel):
    document_ids: List[str]
    aspect: str = "general"  # e.g. methodology, conclusions, advantages_disadvantages, general


class CompareResponse(BaseModel):
    document_ids: List[str]
    aspect: str
    comparison: str
    sources_used: List[str]
