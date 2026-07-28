"""
Chunking strategy
-----------------
We use *recursive, sentence-aware, fixed-size chunking with overlap*
rather than naive fixed-character splitting or single-sentence chunks.

Why this strategy (documented per assignment requirement 4.2):
1. Fixed-character-only splitting cuts sentences mid-way, which hurts both
   embedding quality (the vector represents a broken thought) and citation
   readability. We split on paragraph -> sentence boundaries first, then
   pack sentences into chunks up to CHUNK_SIZE characters.
2. A small overlap (CHUNK_OVERLAP, default 120 chars) is kept between
   consecutive chunks so that context spanning a chunk boundary (e.g. a
   claim and its supporting evidence in adjacent sentences) is not lost to
   the retriever.
3. Chunk size (default 800 chars, ~150-200 tokens) is small enough for
   precise retrieval (avoids diluting a chunk's embedding with unrelated
   content) but large enough to remain a coherent, citable unit of text.
4. Each chunk retains its source page number, enabling accurate
   "Page Number(s)" citations in the QA response (requirement 4.4).

This is a pragmatic middle ground between naive fixed-size chunking and
heavier semantic/agentic chunking (e.g. LLM-based chunk boundary
detection), which was judged unnecessary complexity/cost for this scope.
"""
import re
from dataclasses import dataclass
from typing import List, Tuple

from app.core.config import get_settings

settings = get_settings()

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


@dataclass
class TextChunk:
    text: str
    page_number: int
    chunk_index: int


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_sentences(text: str) -> List[str]:
    text = text.replace("\n", " ")
    sentences = _SENTENCE_SPLIT_RE.split(text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_document(pages: List[Tuple[int, str]]) -> List[TextChunk]:
    """Pack sentences (in page order) into overlapping fixed-size chunks."""
    chunk_size = settings.CHUNK_SIZE
    overlap = settings.CHUNK_OVERLAP

    # Flatten to (sentence, page_number) preserving order
    sentence_stream: List[Tuple[str, int]] = []
    for page_num, raw_text in pages:
        cleaned = _clean_text(raw_text)
        if not cleaned:
            continue
        for sentence in _split_sentences(cleaned):
            sentence_stream.append((sentence, page_num))

    chunks: List[TextChunk] = []
    current_text = ""
    current_page = None
    idx = 0

    def flush(next_start_text: str = ""):
        nonlocal current_text, current_page, idx
        if current_text.strip():
            chunks.append(TextChunk(text=current_text.strip(), page_number=current_page or 0, chunk_index=idx))
            idx += 1
        current_text = next_start_text

    for sentence, page_num in sentence_stream:
        if current_page is None:
            current_page = page_num
        candidate = f"{current_text} {sentence}".strip()
        if len(candidate) > chunk_size and current_text:
            # carry the tail of the current chunk forward as overlap
            overlap_text = current_text[-overlap:] if overlap else ""
            flush(next_start_text=overlap_text)
            current_page = page_num
            current_text = f"{current_text} {sentence}".strip()
        else:
            current_text = candidate

    flush()
    return [c for c in chunks if len(c.text) > 5]
