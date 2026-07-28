"""
Document comparison (requirement 4.5): retrieves relevant chunks from EACH
selected document independently (so a smaller/less-similar document isn't
drowned out by a larger one in a single combined retrieval), then asks the
LLM to compare them along the requested aspect.
"""
from typing import List

from sqlalchemy.orm import Session

from app.db import models
from app.schemas.compare import CompareRequest, CompareResponse
from app.services.retrieval_service import retrieve
from app.services.llm_client import get_llm_client
from app.utils.exceptions import DocumentNotFoundError

ASPECT_PROMPTS = {
    "methodology": "Compare the methodologies used in these documents.",
    "advantages_disadvantages": "Compare the advantages and disadvantages discussed in these documents.",
    "similarities": "Identify the similarities between these documents.",
    "differences": "Identify the differences between these documents.",
    "conclusions": "Compare the conclusions of these documents.",
    "implementation": "Compare the implementation approaches described in these documents.",
    "general": "Provide a well-structured comparison of these documents covering their purpose, "
               "approach, and key findings.",
}

SYSTEM_PROMPT = """You are a research assistant that compares multiple documents using ONLY the
provided excerpts. Structure your answer with a short section per document, then a clear
comparison summary. Never invent information not present in the excerpts."""


def compare_documents(db: Session, req: CompareRequest) -> CompareResponse:
    if len(req.document_ids) < 2:
        raise ValueError("At least two document_ids are required for comparison")

    per_doc_context: List[str] = []
    sources_used: List[str] = []

    for doc_id in req.document_ids:
        doc = db.query(models.Document).filter(models.Document.id == doc_id).first()
        if not doc:
            raise DocumentNotFoundError(doc_id)
        sources_used.append(doc.name)

        instruction_query = ASPECT_PROMPTS.get(req.aspect, ASPECT_PROMPTS["general"])
        chunks = retrieve(db, instruction_query, mode="semantic", top_k=5, document_ids=[doc_id])
        excerpt_text = "\n".join(f"- (p.{c['metadata'].get('page_number')}) {c['text']}" for c in chunks)
        per_doc_context.append(f"### Document: {doc.name}\n{excerpt_text or '(no relevant content found)'}")

    aspect_instruction = ASPECT_PROMPTS.get(req.aspect, ASPECT_PROMPTS["general"])
    user_prompt = (
        f"{aspect_instruction}\n\n" + "\n\n".join(per_doc_context) +
        "\n\nProvide the comparison now."
    )
    comparison_text = get_llm_client().complete(SYSTEM_PROMPT, user_prompt, max_tokens=1200)

    log = models.QueryLog(query_text=f"compare:{req.aspect}", mode="compare", document_ids=",".join(req.document_ids))
    db.add(log)
    db.commit()

    return CompareResponse(
        document_ids=req.document_ids,
        aspect=req.aspect,
        comparison=comparison_text,
        sources_used=sources_used,
    )
