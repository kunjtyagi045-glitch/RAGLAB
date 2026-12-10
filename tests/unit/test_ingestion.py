"""
Unit tests for Phase 3 — document ingestion components.

All tests run without real files, loaders, or DB.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


# ── Preprocessor ──────────────────────────────────────────────────────────────

class TestPreprocessor:
    def test_strips_control_characters(self):
        from src.ingestion.preprocessor import preprocess
        dirty = "Hello\x00World\x08"
        assert "\x00" not in preprocess(dirty)
        assert "\x08" not in preprocess(dirty)

    def test_preserves_newlines_and_tabs(self):
        from src.ingestion.preprocessor import preprocess
        text = "line1\n\tindented\nline3"
        result = preprocess(text)
        assert "\n" in result
        assert "\t" in result

    def test_collapses_multiple_blank_lines(self):
        from src.ingestion.preprocessor import preprocess
        text = "para1\n\n\n\n\npara2"
        result = preprocess(text)
        assert "\n\n\n" not in result
        assert "para1" in result
        assert "para2" in result

    def test_unicode_normalisation(self):
        from src.ingestion.preprocessor import preprocess
        # Decomposed "é" (e + combining accent) → composed NFC form
        decomposed = "é"
        result = preprocess(decomposed)
        assert result == "\xe9"

    def test_truncates_at_max_chars(self):
        from src.ingestion.preprocessor import preprocess
        text = "a" * 10
        result = preprocess(text, max_chars=5)
        assert len(result) == 5

    def test_strips_zero_width_chars(self):
        from src.ingestion.preprocessor import preprocess
        text = "hello​world"
        result = preprocess(text)
        assert "​" not in result
        assert "helloworld" in result

    def test_empty_text_returns_empty(self):
        from src.ingestion.preprocessor import preprocess
        assert preprocess("   \n\t  ") == ""


# ── Deduplicator ──────────────────────────────────────────────────────────────

class TestDeduplicator:
    def test_sha256_text_is_deterministic(self):
        from src.ingestion.deduplicator import sha256_text
        h1 = sha256_text("hello world")
        h2 = sha256_text("hello world")
        assert h1 == h2

    def test_sha256_text_differs_for_different_content(self):
        from src.ingestion.deduplicator import sha256_text
        assert sha256_text("abc") != sha256_text("xyz")

    def test_sha256_text_is_hex_64_chars(self):
        from src.ingestion.deduplicator import sha256_text
        h = sha256_text("test")
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)

    def test_sha256_matches_stdlib(self):
        from src.ingestion.deduplicator import sha256_text
        expected = hashlib.sha256("test content".encode()).hexdigest()
        assert sha256_text("test content") == expected

    def test_is_duplicate_true_when_hash_exists(self):
        from src.ingestion.deduplicator import is_duplicate
        existing = {"abc123", "def456"}
        assert is_duplicate("abc123", existing) is True

    def test_is_duplicate_false_when_hash_missing(self):
        from src.ingestion.deduplicator import is_duplicate
        existing = {"abc123"}
        assert is_duplicate("xyz999", existing) is False

    def test_is_duplicate_false_on_empty_set(self):
        from src.ingestion.deduplicator import is_duplicate
        assert is_duplicate("any_hash", set()) is False


# ── Loader dispatcher ─────────────────────────────────────────────────────────

class TestLoaderDispatcher:
    def test_pdf_extension_returns_pdf_loader(self):
        from src.ingestion.loader import get_loader
        from src.ingestion.pdf_loader import PDFLoader
        loader = get_loader("/some/file.pdf")
        assert isinstance(loader, PDFLoader)

    def test_docx_extension_returns_docx_loader(self):
        from src.ingestion.loader import get_loader
        from src.ingestion.docx_loader import DocxLoader
        loader = get_loader("/some/file.docx")
        assert isinstance(loader, DocxLoader)

    def test_csv_extension_returns_csv_loader(self):
        from src.ingestion.loader import get_loader
        from src.ingestion.csv_loader import CSVLoader
        loader = get_loader("/some/file.csv")
        assert isinstance(loader, CSVLoader)

    def test_txt_extension_returns_text_loader(self):
        from src.ingestion.loader import get_loader
        from src.ingestion.text_loader import TextLoader
        loader = get_loader("/some/file.txt")
        assert isinstance(loader, TextLoader)

    def test_md_extension_returns_text_loader(self):
        from src.ingestion.loader import get_loader
        from src.ingestion.text_loader import TextLoader
        loader = get_loader("/some/file.md")
        assert isinstance(loader, TextLoader)

    def test_https_url_returns_web_loader(self):
        from src.ingestion.loader import get_loader
        from src.ingestion.web_loader import WebLoader
        loader = get_loader("https://example.com/page")
        assert isinstance(loader, WebLoader)

    def test_unsupported_extension_raises(self):
        from src.core.exceptions import UnsupportedFileTypeError
        from src.ingestion.loader import get_loader
        with pytest.raises(UnsupportedFileTypeError):
            get_loader("/some/file.xlsx")


# ── Text loader (real I/O with tmp files) ─────────────────────────────────────

class TestTextLoader:
    def test_loads_utf8_file(self, tmp_path):
        from src.ingestion.text_loader import TextLoader
        f = tmp_path / "test.txt"
        f.write_text("Hello, RAGLab!\nSecond line.", encoding="utf-8")
        docs = TextLoader().load(f)
        assert len(docs) == 1
        assert "Hello, RAGLab!" in docs[0].text
        assert docs[0].source_type == "txt"

    def test_raises_on_empty_file(self, tmp_path):
        from src.core.exceptions import DocumentProcessingError
        from src.ingestion.text_loader import TextLoader
        f = tmp_path / "empty.txt"
        f.write_text("   \n\t  ", encoding="utf-8")
        with pytest.raises(DocumentProcessingError):
            TextLoader().load(f)

    def test_metadata_includes_line_count(self, tmp_path):
        from src.ingestion.text_loader import TextLoader
        f = tmp_path / "lines.txt"
        f.write_text("line1\nline2\nline3", encoding="utf-8")
        docs = TextLoader().load(f)
        assert docs[0].metadata["line_count"] == 2


# ── Web loader SSRF protection ─────────────────────────────────────────────────

class TestWebLoaderSSRF:
    def test_localhost_blocked(self):
        from src.core.exceptions import SSRFBlockedError
        from src.ingestion.web_loader import _validate_url
        with pytest.raises(SSRFBlockedError):
            _validate_url("http://127.0.0.1/secret")

    def test_private_ip_blocked(self):
        from src.core.exceptions import SSRFBlockedError
        from src.ingestion.web_loader import _validate_url
        with pytest.raises(SSRFBlockedError):
            _validate_url("http://192.168.1.1/admin")

    def test_aws_metadata_blocked(self):
        from src.core.exceptions import SSRFBlockedError
        from src.ingestion.web_loader import _validate_url
        with pytest.raises(SSRFBlockedError):
            _validate_url("http://169.254.169.254/latest/meta-data/")

    def test_non_http_scheme_blocked(self):
        from src.core.exceptions import SSRFBlockedError
        from src.ingestion.web_loader import _validate_url
        with pytest.raises(SSRFBlockedError):
            _validate_url("ftp://example.com/file.txt")

    def test_file_scheme_blocked(self):
        from src.core.exceptions import SSRFBlockedError
        from src.ingestion.web_loader import _validate_url
        with pytest.raises(SSRFBlockedError):
            _validate_url("file:///etc/passwd")


# ── Ingestion service (mocked loader + DB) ────────────────────────────────────

class TestIngestionService:
    @pytest.mark.asyncio
    async def test_ingest_success(self, tmp_path):
        from src.ingestion.ingestion_service import ingest_document
        from src.ingestion.loader import RawDocument

        txt_file = tmp_path / "sample.txt"
        txt_file.write_text("This is a test document with enough content.", encoding="utf-8")

        mock_doc = MagicMock()
        mock_doc.id = "doc-uuid-1"
        mock_job = MagicMock()
        mock_job.id = "job-uuid-1"

        mock_repo = MagicMock()
        mock_repo.get_content_hashes = AsyncMock(return_value=set())
        mock_repo.create = AsyncMock(return_value=mock_doc)
        mock_repo.create_job = AsyncMock(return_value=mock_job)

        with patch("src.ingestion.ingestion_service.DocumentRepository", return_value=mock_repo):
            result = await ingest_document(
                source=txt_file,
                workspace_id="ws-1",
                owner_id="user-1",
                db=AsyncMock(),
            )

        assert result.document_id == "doc-uuid-1"
        assert result.job_id == "job-uuid-1"
        assert result.is_duplicate is False

    @pytest.mark.asyncio
    async def test_ingest_duplicate_raises(self, tmp_path):
        from src.core.exceptions import DocumentAlreadyExistsError
        from src.ingestion.deduplicator import sha256_text
        from src.ingestion.ingestion_service import ingest_document
        from src.ingestion.preprocessor import preprocess

        txt_file = tmp_path / "dup.txt"
        content = "Duplicate document content."
        txt_file.write_text(content, encoding="utf-8")

        clean = preprocess(content)
        existing_hash = sha256_text(clean)

        mock_repo = MagicMock()
        mock_repo.get_content_hashes = AsyncMock(return_value={existing_hash})

        with patch("src.ingestion.ingestion_service.DocumentRepository", return_value=mock_repo):
            with pytest.raises(DocumentAlreadyExistsError):
                await ingest_document(
                    source=txt_file,
                    workspace_id="ws-1",
                    owner_id="user-1",
                    db=AsyncMock(),
                )

    @pytest.mark.asyncio
    async def test_ingest_duplicate_allowed(self, tmp_path):
        from src.ingestion.deduplicator import sha256_text
        from src.ingestion.ingestion_service import ingest_document
        from src.ingestion.preprocessor import preprocess

        txt_file = tmp_path / "dup.txt"
        content = "Duplicate document content."
        txt_file.write_text(content, encoding="utf-8")

        clean = preprocess(content)
        existing_hash = sha256_text(clean)

        mock_doc = MagicMock()
        mock_doc.id = "doc-2"
        mock_job = MagicMock()
        mock_job.id = "job-2"

        mock_repo = MagicMock()
        mock_repo.get_content_hashes = AsyncMock(return_value={existing_hash})
        mock_repo.create = AsyncMock(return_value=mock_doc)
        mock_repo.create_job = AsyncMock(return_value=mock_job)

        with patch("src.ingestion.ingestion_service.DocumentRepository", return_value=mock_repo):
            result = await ingest_document(
                source=txt_file,
                workspace_id="ws-1",
                owner_id="user-1",
                db=AsyncMock(),
                allow_duplicate=True,
            )

        assert result.is_duplicate is True
