"""
PDF loader using PyMuPDF (fitz).
Preserves page numbers and extracts basic metadata (title, author, page count).
"""

from __future__ import annotations

from pathlib import Path

from src.core.exceptions import DocumentProcessingError
from src.ingestion.loader import BaseLoader, RawDocument


class PDFLoader(BaseLoader):
    def load(self, source: str | Path) -> list[RawDocument]:
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise DocumentProcessingError(
                "PyMuPDF is not installed. Add pymupdf to requirements."
            ) from exc

        path = Path(source)
        try:
            doc = fitz.open(str(path))
        except Exception as exc:
            raise DocumentProcessingError(
                f"Cannot open PDF '{path.name}': {exc}"
            ) from exc

        metadata = {
            "title": doc.metadata.get("title", "") or path.stem,
            "author": doc.metadata.get("author", ""),
            "page_count": doc.page_count,
            "file_size_bytes": path.stat().st_size,
        }

        pages: list[RawDocument] = []
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if not text.strip():
                continue
            pages.append(RawDocument(
                text=text,
                source_type="pdf",
                filename=path.name,
                page_number=page_num,
                metadata={**metadata, "page_number": page_num},
            ))

        doc.close()

        if not pages:
            raise DocumentProcessingError(
                f"No extractable text found in '{path.name}'. "
                "The PDF may be image-only or encrypted."
            )

        return pages
