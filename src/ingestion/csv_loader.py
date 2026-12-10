"""
CSV loader using pandas.
Converts rows to natural-language sentences so they can be chunked and embedded.
Also preserves structured metadata (columns, row count).
"""

from __future__ import annotations

from pathlib import Path

from src.core.exceptions import DocumentProcessingError
from src.ingestion.loader import BaseLoader, RawDocument

_MAX_ROWS = 50_000


class CSVLoader(BaseLoader):
    def load(self, source: str | Path) -> list[RawDocument]:
        try:
            import pandas as pd
        except ImportError as exc:
            raise DocumentProcessingError(
                "pandas is not installed. Add pandas to requirements."
            ) from exc

        path = Path(source)
        try:
            df = pd.read_csv(str(path), nrows=_MAX_ROWS)
        except Exception as exc:
            raise DocumentProcessingError(
                f"Cannot parse CSV '{path.name}': {exc}"
            ) from exc

        if df.empty:
            raise DocumentProcessingError(f"CSV '{path.name}' has no rows.")

        columns = list(df.columns)
        lines: list[str] = []
        for _, row in df.iterrows():
            parts = [f"{col}: {val}" for col, val in row.items() if str(val).strip() not in {"", "nan"}]
            if parts:
                lines.append("; ".join(parts))

        full_text = "\n".join(lines)
        if not full_text.strip():
            raise DocumentProcessingError(
                f"No usable content extracted from CSV '{path.name}'."
            )

        metadata = {
            "title": path.stem,
            "columns": columns,
            "row_count": len(df),
            "file_size_bytes": path.stat().st_size,
        }

        return [RawDocument(
            text=full_text,
            source_type="csv",
            filename=path.name,
            metadata=metadata,
        )]
