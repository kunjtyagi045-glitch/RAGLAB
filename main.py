"""
RAGLab — entry point.

Run locally (inside Docker or with Python 3.11 venv):
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.core.config import get_settings
from src.core.exceptions import (
    AuthenticationError,
    AuthorizationError,
    DocumentNotFoundError,
    FileTooLargeError,
    InputValidationError,
    RAGLabError,
    UnsupportedFileTypeError,
    WorkspaceNotFoundError,
)
from src.database.database import close_db, init_db
from src.utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("raglab.starting", env=settings.app_env)
    await init_db(settings.database_url)
    logger.info("raglab.ready")
    yield
    await close_db()
    logger.info("raglab.shutdown")


# ── Application factory ───────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="RAGLab",
        description=(
            "Enterprise multi-user RAG system with hybrid retrieval, "
            "RBAC, multi-document reasoning, and streaming."
        ),
        version="0.1.0",
        docs_url="/docs" if settings.is_development else None,
        redoc_url="/redoc" if settings.is_development else None,
        lifespan=lifespan,
    )

    _register_middleware(app)
    _register_exception_handlers(app)
    _register_routers(app)

    return app


def _register_middleware(app: FastAPI) -> None:
    from src.security.security_headers import SecurityHeadersMiddleware
    from src.security.rate_limiter import RateLimiterMiddleware

    origins = ["http://localhost:3000", "http://localhost:5173"]
    if settings.is_production:
        origins = []

    # Order matters — Starlette wraps middleware in reverse; last added = outermost.
    # Desired order (outermost → innermost): SecurityHeaders → RateLimiter → CORS → App
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RateLimiterMiddleware, enabled=not settings.is_testing)
    app.add_middleware(SecurityHeadersMiddleware, production=settings.is_production)

    @app.middleware("http")
    async def attach_request_id(request: Request, call_next):
        import uuid
        import structlog

        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


def _register_exception_handlers(app: FastAPI) -> None:

    @app.exception_handler(AuthenticationError)
    async def handle_authentication_error(request: Request, exc: AuthenticationError):
        return _error_response(status.HTTP_401_UNAUTHORIZED, exc.message, exc.detail)

    @app.exception_handler(AuthorizationError)
    async def handle_authorization_error(request: Request, exc: AuthorizationError):
        return _error_response(status.HTTP_403_FORBIDDEN, "Access denied.")

    @app.exception_handler(DocumentNotFoundError)
    async def handle_document_not_found(request: Request, exc: DocumentNotFoundError):
        return _error_response(status.HTTP_404_NOT_FOUND, exc.message)

    @app.exception_handler(WorkspaceNotFoundError)
    async def handle_workspace_not_found(request: Request, exc: WorkspaceNotFoundError):
        return _error_response(status.HTTP_404_NOT_FOUND, exc.message)

    @app.exception_handler(InputValidationError)
    async def handle_input_validation(request: Request, exc: InputValidationError):
        return _error_response(status.HTTP_422_UNPROCESSABLE_ENTITY, exc.message, exc.detail)

    @app.exception_handler(UnsupportedFileTypeError)
    async def handle_unsupported_file(request: Request, exc: UnsupportedFileTypeError):
        return _error_response(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, exc.message)

    @app.exception_handler(FileTooLargeError)
    async def handle_file_too_large(request: Request, exc: FileTooLargeError):
        return _error_response(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, exc.message)

    @app.exception_handler(RAGLabError)
    async def handle_generic_raglab_error(request: Request, exc: RAGLabError):
        logger.warning("unhandled_raglab_error", error=exc.message, detail=exc.detail)
        return _error_response(status.HTTP_500_INTERNAL_SERVER_ERROR, "An internal error occurred.")

    @app.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception):
        logger.exception("unexpected_error", error=str(exc))
        return _error_response(status.HTTP_500_INTERNAL_SERVER_ERROR, "An unexpected error occurred.")


def _register_routers(app: FastAPI) -> None:
    from src.api.endpoints.auth import router as auth_router
    from src.api.endpoints.documents import jobs_router, router as documents_router
    from src.api.endpoints.health import router as health_router
    from src.api.endpoints.query import router as query_router
    from src.api.endpoints.users import router as users_router
    from src.api.endpoints.workspaces import router as workspaces_router

    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(users_router)
    app.include_router(workspaces_router)
    app.include_router(documents_router, prefix="/api/v1")
    app.include_router(jobs_router, prefix="/api/v1")
    app.include_router(query_router, prefix="/api/v1/workspaces", tags=["query"])


def _error_response(status_code: int, message: str, detail: Any = None) -> JSONResponse:
    body: dict[str, Any] = {"error": message}
    if detail:
        body["detail"] = detail
    return JSONResponse(status_code=status_code, content=body)


app = create_app()
