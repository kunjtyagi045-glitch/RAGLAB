"""
Centralized exception hierarchy for RAGLab.

All application-specific exceptions inherit from RAGLabError so callers
can catch everything with a single base type, or be specific where needed.
HTTP mapping lives in main.py exception handlers — not here.
"""

from __future__ import annotations


class RAGLabError(Exception):
    """Base exception for all RAGLab errors."""

    def __init__(self, message: str, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail


# ── Authentication / Authorization ────────────────────────────────────────────

class AuthenticationError(RAGLabError):
    """Invalid credentials, expired token, or missing token."""


class TokenExpiredError(AuthenticationError):
    """JWT or refresh token has expired."""


class TokenInvalidError(AuthenticationError):
    """JWT signature or claims are invalid."""


class AccountDisabledError(AuthenticationError):
    """The user account has been deactivated."""


class AuthorizationError(RAGLabError):
    """The authenticated user lacks permission for the requested resource."""


class WorkspaceMembershipError(AuthorizationError):
    """User is not a member of the target workspace."""


class PermissionDeniedError(AuthorizationError):
    """User does not hold the required permission."""


# ── Users / Workspaces ────────────────────────────────────────────────────────

class UserNotFoundError(RAGLabError):
    """No user with the given ID or email exists."""


class UserAlreadyExistsError(RAGLabError):
    """A user with the given email already exists."""


class WorkspaceNotFoundError(RAGLabError):
    """No workspace with the given ID exists."""


class WorkspaceAlreadyExistsError(RAGLabError):
    """A workspace with the given name already exists for this owner."""


class RoleNotFoundError(RAGLabError):
    """No role with the given name or ID exists."""


# ── Documents ─────────────────────────────────────────────────────────────────

class DocumentNotFoundError(RAGLabError):
    """No document with the given ID exists or is accessible."""


class DocumentAccessDeniedError(AuthorizationError):
    """User does not have the required permission on this document."""


class DuplicateDocumentError(RAGLabError):
    """A document with the same content hash already exists in this workspace."""


class UnsupportedFileTypeError(RAGLabError):
    """The uploaded file type is not supported."""


class FileTooLargeError(RAGLabError):
    """The uploaded file exceeds the configured size limit."""


class CorruptedFileError(RAGLabError):
    """The uploaded file cannot be parsed or is corrupted."""


class EmptyDocumentError(RAGLabError):
    """The document contains no extractable text."""


class DocumentAlreadyExistsError(RAGLabError):
    """A document with the same content hash already exists in this workspace."""


# ── Ingestion / Indexing ──────────────────────────────────────────────────────

class IngestionError(RAGLabError):
    """Generic ingestion pipeline failure."""


class DocumentProcessingError(IngestionError):
    """Failed to extract or process content from a document."""


class IndexingError(RAGLabError):
    """FAISS, BM25, or ChromaDB indexing failure."""


class IndexInconsistencyError(IndexingError):
    """The derived indexes are inconsistent with the authoritative store."""


# ── Retrieval ─────────────────────────────────────────────────────────────────

class RetrievalError(RAGLabError):
    """Generic retrieval failure."""


class EmbeddingError(RAGLabError):
    """Embedding generation failed."""


class EmbeddingDimensionMismatchError(EmbeddingError):
    """The embedding dimension does not match the configured dimension."""


# ── LLM ───────────────────────────────────────────────────────────────────────

class LLMError(RAGLabError):
    """Generic LLM provider error."""


class LLMRateLimitError(LLMError):
    """The LLM provider returned a rate-limit response."""


class LLMTimeoutError(LLMError):
    """The LLM provider did not respond within the timeout."""


# ── Cache ─────────────────────────────────────────────────────────────────────

class CacheError(RAGLabError):
    """Redis or cache operation failed."""


# ── Validation ────────────────────────────────────────────────────────────────

class InputValidationError(RAGLabError):
    """User-supplied input failed validation."""


class SSRFError(RAGLabError):
    """The supplied URL targets a disallowed network range (SSRF protection)."""


SSRFBlockedError = SSRFError


# ── Configuration ─────────────────────────────────────────────────────────────

class ConfigurationError(RAGLabError):
    """The application configuration is invalid or incomplete."""
