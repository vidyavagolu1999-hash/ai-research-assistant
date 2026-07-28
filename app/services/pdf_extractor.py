"""
Text extraction from PDF files.

Uses pdfplumber (better layout/table handling) with a pypdf fallback for
PDFs that pdfplumber struggles with (e.g. malformed xref tables).
Returns a list of (page_number, raw_text) tuples so downstream chunking
can preserve page attribution for citations.
"""
from typing import List, Tuple

import pdfplumber
from pypdf import PdfReader

from app.utils.logger import get_logger

logger = get_logger(__name__)


def extract_pages(file_path: str) -> List[Tuple[int, str]]:
    pages: List[Tuple[int, str]] = []
    try:
        with pdfplumber.open(file_path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                pages.append((i, text))
        if any(text.strip() for _, text in pages):
            return pages
        logger.warning("pdfplumber returned empty text for {}, falling back to pypdf", file_path)
    except Exception as e:
        logger.warning("pdfplumber failed for {} ({}), falling back to pypdf", file_path, e)

    reader = PdfReader(file_path)
    pages = [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]
    return pages


def get_page_count(file_path: str) -> int:
    try:
        reader = PdfReader(file_path)
        return len(reader.pages)
    except Exception:
        return 0
