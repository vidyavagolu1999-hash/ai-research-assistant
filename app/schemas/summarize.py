from typing import List, Optional
from pydantic import BaseModel


class SummarizeRequest(BaseModel):
    document_id: str
    summary_types: Optional[List[str]] = None  # subset of executive/technical/bullet/key_takeaways


class SummarizeResponse(BaseModel):
    document_id: str
    executive_summary: Optional[str] = None
    technical_summary: Optional[str] = None
    bullet_point_summary: Optional[List[str]] = None
    key_takeaways: Optional[List[str]] = None
