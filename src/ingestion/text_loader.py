"""
Plain text / Markdown loader.
Reads UTF-8 with BOM stripping; falls back to latin-1 on decode error.
"""

from __future__ import annotations

from pathlib import Path

from src.core.exceptions import DocumentProcessingError
from src.ingestion.loader import BaseLoader, RawDocument

_MAX_BYTES = 50 * 1024 * 1024  # 50 MiB hard cap


class TextLoader(BaseLoader):
    def load(self, source: str | Path) -> list[RawDocument]:
        path = Path(source)

        if path.stat().st_size > _MAX_BYTES:
            raise DocumentProcessingError(
                f"File '{path.name}' exceeds the 50 MiB limit for text documents."
            )

        try:
            text = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = path.read_text(encoding="latin-1")
            except Exception as exc:
                raise DocumentProcessingError(
                    f"Cannot decode '{path.name}': {exc}"
                ) from exc

        if not text.strip():
            raise DocumentProcessingError(f"File '{path.name}' is empty.")

        source_type = "txt" if path.suffix.lower() != ".md" else "txt"
        metadata = {
            "title": path.stem,
            "file_size_bytes": path.stat().st_size,
            "line_count": text.count("\n"),
        }

        return [RawDocument(
            text=text,
            source_type=source_type,
            filename=path.name,
            metadata=metadata,
        )]
