from typing import Optional
from pydantic import BaseModel


class ClassificationResult(BaseModel):
    document_id: str
    predicted_category: str
    confidence: float
    below_threshold: bool = False


class ClassifyTextRequest(BaseModel):
    text: str
