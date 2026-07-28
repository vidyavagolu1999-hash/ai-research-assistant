"""
Unifies keyword / semantic / hybrid retrieval behind one function so QA,
compare, and summarize services all retrieve context the same way.

When to use each mode (documented per requirement 4.9):
  - keyword (BM25): best for exact terms, acronyms, proper nouns, code
    identifiers, error codes — cases where the *exact wording* matters and
    semantic paraphrase could retrieve the wrong section.
  - semantic (embeddings): best for conceptual/natural-language questions
    ("what are the limitations of this approach") where relevant content
    may use different wording than the query.
  - hybrid: default recommendation for a general-purpose assistant — blends
    both scores (HYBRID_ALPHA controls the semantic/keyword weighting) so
    a query benefits from both exact-match precision and conceptual recall.
"""
from typing import List, Optional, Dict, Any

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.services.embedding_service import get_embedding_service
from app.services.vector_store import get_vector_store
from app.services.keyword_search import bm25_search

settings = get_settings()


def _semantic_search(query: str, top_k: int, document_ids: Optional[List[str]]) -> List[Dict[str, Any]]:
    query_vec = get_embedding_service().embed_query(query)
    return get_vector_store().query(query_vec, top_k=top_k, document_ids=document_ids)


def retrieve(
    db: Session,
    query: str,
    mode: str = "semantic",
    top_k: Optional[int] = None,
    document_ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    top_k = top_k or settings.TOP_K

    if mode == "keyword":
        return bm25_search(db, query, top_k, document_ids)

    if mode == "semantic":
        return _semantic_search(query, top_k, document_ids)

    # hybrid: blend normalized scores from both retrievers
    semantic_results = _semantic_search(query, top_k * 2, document_ids)
    keyword_results = bm25_search(db, query, top_k * 2, document_ids)

    alpha = settings.HYBRID_ALPHA
    combined: Dict[str, Dict[str, Any]] = {}
    for r in semantic_results:
        combined[r["id"]] = {**r, "score": alpha * r["score"]}
    for r in keyword_results:
        if r["id"] in combined:
            combined[r["id"]]["score"] += (1 - alpha) * r["score"]
        else:
            combined[r["id"]] = {**r, "score": (1 - alpha) * r["score"]}

    ranked = sorted(combined.values(), key=lambda x: x["score"], reverse=True)
    return ranked[:top_k]
