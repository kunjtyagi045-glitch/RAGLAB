"""
Abstract base loader and loader dispatcher.

All loaders return a list of RawDocument — a lightweight container
carrying extracted text + metadata before chunking.
The dispatcher picks the right loader based on file extension or URL.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.core.exceptions import UnsupportedFileTypeError

SUPPORTED_EXTENSIONS: set[str] = {".pdf", ".docx", ".csv", ".txt", ".md"}
SUPPORTED_SOURCE_TYPES: set[str] = {"pdf", "docx", "csv", "txt", "url"}


@dataclass
class RawDocument:
    """
    Text + metadata extracted from a source file before any chunking.
    One file typically produces one RawDocument, but multi-page PDFs
    may produce one per page when page-level metadata is needed.
    """
    text: str
    source_type: str
    filename: str
    source_url: str | None = None
    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseLoader(ABC):
    @abstractmethod
    def load(self, source: str | Path) -> list[RawDocument]:
        """
        Load a source and return extracted RawDocuments.
        source is a file path (str or Path) or a URL string.
        """


def get_loader(source: str | Path) -> BaseLoader:
    """
    Return the appropriate loader for the given source.
    source can be a file path or a URL.
    """
    s = str(source)

    if s.startswith("http://") or s.startswith("https://"):
        from src.ingestion.web_loader import WebLoader
        return WebLoader()

    ext = Path(s).suffix.lower()
    if ext == ".pdf":
        from src.ingestion.pdf_loader import PDFLoader
        return PDFLoader()
    elif ext == ".docx":
        from src.ingestion.docx_loader import DocxLoader
        return DocxLoader()
    elif ext == ".csv":
        from src.ingestion.csv_loader import CSVLoader
        return CSVLoader()
    elif ext in {".txt", ".md"}:
        from src.ingestion.text_loader import TextLoader
        return TextLoader()
    else:
        raise UnsupportedFileTypeError(
            f"File type '{ext}' is not supported.",
            detail=f"Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )
