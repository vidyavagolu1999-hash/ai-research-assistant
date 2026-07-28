"""
Keyword search using BM25 (rank_bm25), built in-memory over all chunks of
the target documents. Rebuilding per-request keeps this stateless and
simple; for very large corpora this would move to a persisted BM25 index
or OpenSearch/Elasticsearch (documented as a scaling limitation in README).
"""
from typing import List, Optional, Dict, Any

from rank_bm25 import BM25Okapi
from sqlalchemy.orm import Session

from app.db import models


def _tokenize(text: str) -> List[str]:
    return text.lower().split()


def bm25_search(
    db: Session,
    query: str,
    top_k: int,
    document_ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    q = db.query(models.Chunk)
    if document_ids:
        q = q.filter(models.Chunk.document_id.in_(document_ids))
    chunks = q.all()
    if not chunks:
        return []

    corpus = [_tokenize(c.text) for c in chunks]
    bm25 = BM25Okapi(corpus)
    scores = bm25.get_scores(_tokenize(query))

    ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)[:top_k]
    max_score = max((s for _, s in ranked), default=1.0) or 1.0

    results = []
    for chunk, score in ranked:
        if score <= 0:
            continue
        results.append({
            "id": chunk.id,
            "text": chunk.text,
            "score": float(score / max_score),  # normalize to 0-1 for hybrid blending
            "metadata": {
                "document_id": chunk.document_id,
                "document_name": chunk.document.name,
                "page_number": chunk.page_number,
                "chunk_index": chunk.chunk_index,
            },
        })
    return results
