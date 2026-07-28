from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.search import SearchRequest, SearchResponse, SearchResultItem
from app.services.retrieval_service import retrieve

router = APIRouter(prefix="/search", tags=["Semantic Search"])


@router.post("", response_model=SearchResponse)
def search(req: SearchRequest, db: Session = Depends(get_db)):
    results = retrieve(db, req.query, mode=req.mode, top_k=req.top_k, document_ids=req.document_ids)
    return SearchResponse(
        query=req.query,
        mode=req.mode,
        results=[
            SearchResultItem(
                document_id=r["metadata"]["document_id"],
                document_name=r["metadata"]["document_name"],
                page_number=r["metadata"].get("page_number"),
                chunk_index=r["metadata"]["chunk_index"],
                text=r["text"],
                score=round(r["score"], 4),
            ) for r in results
        ],
    )
