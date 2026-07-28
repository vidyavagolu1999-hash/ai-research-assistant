from typing import Optional
from pydantic import BaseModel


class ChatSessionOut(BaseModel):
    id: str

    class Config:
        from_attributes = True
