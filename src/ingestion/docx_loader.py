"""
DOCX loader using python-docx.
Extracts paragraphs and table cells. Preserves heading structure in metadata.
"""

from __future__ import annotations

from pathlib import Path

from src.core.exceptions import DocumentProcessingError
from src.ingestion.loader import BaseLoader, RawDocument


class DocxLoader(BaseLoader):
    def load(self, source: str | Path) -> list[RawDocument]:
        try:
            from docx import Document as DocxDocument
        except ImportError as exc:
            raise DocumentProcessingError(
                "python-docx is not installed. Add python-docx to requirements."
            ) from exc

        path = Path(source)
        try:
            doc = DocxDocument(str(path))
        except Exception as exc:
            raise DocumentProcessingError(
                f"Cannot open DOCX '{path.name}': {exc}"
            ) from exc

        parts: list[str] = []

        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                parts.append(text)

        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))

        full_text = "\n".join(parts)
        if not full_text.strip():
            raise DocumentProcessingError(
                f"No extractable text found in '{path.name}'."
            )

        core_props = doc.core_properties
        metadata = {
            "title": core_props.title or path.stem,
            "author": core_props.author or "",
            "paragraph_count": len(doc.paragraphs),
            "file_size_bytes": path.stat().st_size,
        }

        return [RawDocument(
            text=full_text,
            source_type="docx",
            filename=path.name,
            metadata=metadata,
        )]
