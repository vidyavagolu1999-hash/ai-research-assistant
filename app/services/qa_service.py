"""
RAG Question Answering (requirement 4.4).

Flow: resolve conversation scope -> retrieve chunks -> build a grounded
prompt (context + citation instructions) -> call LLM -> parse/attach
citations -> log turn to conversation memory -> log query for analytics.

The system prompt explicitly instructs the model to answer ONLY from the
provided context and to say so plainly if the answer isn't supported,
which is what the assignment calls out as a hard requirement.
"""
from typing import List

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db import models
from app.schemas.qa import QARequest, QAResponse, RetrievedChunk
from app.services.retrieval_service import retrieve
from app.services.llm_client import get_llm_client
from app.services.memory_service import get_or_create_session, resolve_document_scope, record_turn, get_recent_history
from app.services.document_service import increment_query_count

settings = get_settings()

SYSTEM_PROMPT = """You are a research assistant that answers questions using ONLY the provided
document context. Do not use outside knowledge and do not guess.
Rules:
- If the context does not contain enough information to answer, clearly say:
  "I could not find enough information in the uploaded documents to answer this."
- When you do answer, ground every claim in the given context.
- Be concise and precise. Prefer short, well-structured answers.
- Do not fabricate page numbers, document names, or facts not present in the context."""


def _build_context_block(chunks: List[dict]) -> str:
    lines = []
    for i, c in enumerate(chunks, start=1):
        meta = c["metadata"]
        lines.append(
            f"[Source {i} | Document: {meta.get('document_name')} | Page: {meta.get('page_number')}]\n{c['text']}"
        )
    return "\n\n".join(lines)


def answer_question(db: Session, req: QARequest) -> QAResponse:
    session = get_or_create_session(db, req.session_id)
    scoped_document_ids = resolve_document_scope(db, session, req.document_ids)

    history = get_recent_history(db, session, limit=6)
    history_text = "\n".join(f"{m.role}: {m.content}" for m in history) if history else "(no prior turns)"

    retrieved = retrieve(
        db, req.question, mode=req.search_mode, top_k=req.top_k, document_ids=scoped_document_ids
    )

    answerable = len(retrieved) > 0
    if not retrieved:
        answer_text = "I could not find enough information in the uploaded documents to answer this."
        confidence = 0.0
    else:
        context_block = _build_context_block(retrieved)
        user_prompt = (
            f"Conversation so far:\n{history_text}\n\n"
            f"Document context:\n{context_block}\n\n"
            f"Question: {req.question}\n\n"
            "Answer using only the context above."
        )
        answer_text = get_llm_client().complete(SYSTEM_PROMPT, user_prompt, max_tokens=800)
        confidence = round(sum(c["score"] for c in retrieved) / len(retrieved), 3)

    source_documents = sorted({c["metadata"]["document_name"] for c in retrieved})
    document_ids_used = sorted({c["metadata"]["document_id"] for c in retrieved})
    page_numbers = sorted({c["metadata"]["page_number"] for c in retrieved if c["metadata"].get("page_number")})

    record_turn(db, session, "user", req.question, referenced_document_ids=document_ids_used)
    record_turn(db, session, "assistant", answer_text, referenced_document_ids=document_ids_used)

    log = models.QueryLog(query_text=req.question, mode="qa", document_ids=",".join(document_ids_used))
    db.add(log)
    db.commit()
    increment_query_count(db, document_ids_used)

    return QAResponse(
        answer=answer_text,
        source_documents=source_documents,
        page_numbers=page_numbers,
        retrieved_context=[
            RetrievedChunk(
                document_id=c["metadata"]["document_id"],
                document_name=c["metadata"]["document_name"],
                page_number=c["metadata"].get("page_number"),
                chunk_index=c["metadata"]["chunk_index"],
                text=c["text"],
                score=round(c["score"], 4),
            ) for c in retrieved
        ],
        confidence_score=confidence,
        session_id=session.id,
        answerable=answerable,
    )
