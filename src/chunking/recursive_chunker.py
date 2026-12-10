"""
Recursive character text splitter using LangChain's implementation.

Tries to split on paragraph breaks → newlines → sentences → words → chars,
falling back to the next separator when the current one doesn't reduce the
chunk below chunk_size. This produces semantically cleaner splits than
fixed-size chunking.
"""

from __future__ import annotations

from src.chunking.base import BaseChunker, ChunkData
from src.core.exceptions import DocumentProcessingError


class RecursiveChunker(BaseChunker):
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: list[str] | None = None,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ".", "!", "?", " ", ""]

    def chunk(self, text: str, **kwargs) -> list[ChunkData]:
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError as exc:
            raise DocumentProcessingError(
                "langchain-text-splitters is not installed."
            ) from exc

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self.separators,
            length_function=len,
            add_start_index=True,
        )

        lc_docs = splitter.create_documents([text])
        chunks: list[ChunkData] = []

        for i, doc in enumerate(lc_docs):
            start = doc.metadata.get("start_index", 0)
            chunk_text = doc.page_content.strip()
            if chunk_text:
                chunks.append(ChunkData(
                    text=chunk_text,
                    chunk_index=i,
                    char_start=start,
                    char_end=start + len(doc.page_content),
                ))

        return chunks
