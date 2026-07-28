from datetime import datetime
from typing import Optional
from pydantic import BaseModel


class DocumentOut(BaseModel):
    id: str
    name: str
    upload_timestamp: datetime
    total_pages: int
    total_chunks: int
    processing_status: str
    predicted_category: Optional[str] = None
    category_confidence: Optional[float] = None
    error_message: Optional[str] = None

    class Config:
        from_attributes = True


class DocumentUploadResponse(BaseModel):
    document: DocumentOut
    message: str
