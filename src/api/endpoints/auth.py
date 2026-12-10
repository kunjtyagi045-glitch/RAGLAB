"""
Authentication endpoints.

POST /api/v1/auth/register  — create account
POST /api/v1/auth/login     — issue access + refresh tokens
POST /api/v1/auth/logout    — revoke refresh token
POST /api/v1/auth/refresh   — rotate tokens
GET  /api/v1/auth/me        — current user info
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas import (
    ChangePasswordRequest,
    LoginRequest,
    MeResponse,
    MessageResponse,
    RegisterRequest,
    SelectWorkspaceRequest,
    TokenResponse,
    UserResponse,
)
from src.auth.authentication import (
    get_current_user_context,
    login,
    logout,
    refresh_tokens,
    register,
    select_workspace,
)
from src.auth.session_manager import (
    clear_refresh_cookie,
    get_refresh_token_from_cookie,
    set_refresh_cookie,
)
from src.core.config import get_settings
from src.core.dependencies import get_current_user_context as auth_dep
from src.core.exceptions import AuthenticationError
from src.core.schemas import UserContext
from src.database.database import get_db
from src.users.user_service import change_password, get_user_by_id

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])
_settings = get_settings()


@router.post("/register", response_model=UserResponse, status_code=201)
async def register_endpoint(
    body: RegisterRequest,
    db: AsyncSession = Depends(get_db),
) -> UserResponse:
    user, workspace_id = await register(body.email, body.password, body.full_name, db)
    return UserResponse(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        is_active=user.is_active,
        is_verified=user.is_verified,
        workspace_id=workspace_id,
    )


@router.post("/login", response_model=TokenResponse)
async def login_endpoint(
    body: LoginRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    user_agent = request.headers.get("User-Agent")
    ip_address = request.client.host if request.client else None

    access_token, raw_refresh, expires_at = await login(
        email=body.email,
        password=body.password,
        workspace_id=body.workspace_id,
        db=db,
        user_agent=user_agent,
        ip_address=ip_address,
    )

    set_refresh_cookie(response, raw_refresh, expires_at)

    return TokenResponse(
        access_token=access_token,
        expires_in=_settings.security.access_token_expire_minutes * 60,
    )


@router.post("/logout", response_model=MessageResponse)
async def logout_endpoint(
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> MessageResponse:
    raw_token = get_refresh_token_from_cookie(request)
    if raw_token:
        await logout(raw_token, db)
    clear_refresh_cookie(response)
    return MessageResponse(message="Logged out successfully.")


@router.post("/refresh", response_model=TokenResponse)
async def refresh_endpoint(
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    raw_token = get_refresh_token_from_cookie(request)
    if not raw_token:
        raise AuthenticationError("No refresh token provided.")

    # workspace_id must come from the existing token's linked user — extracted below
    # For the refresh call we need the workspace_id; we pass it via a header or
    # re-derive it. Here we use an X-Workspace-ID header as a lightweight signal.
    workspace_id = request.headers.get("X-Workspace-ID", "")
    if not workspace_id:
        raise AuthenticationError("X-Workspace-ID header is required for token refresh.")

    user_agent = request.headers.get("User-Agent")
    ip_address = request.client.host if request.client else None

    access_token, raw_new, expires_at = await refresh_tokens(
        raw_refresh_token=raw_token,
        workspace_id=workspace_id,
        db=db,
        user_agent=user_agent,
        ip_address=ip_address,
    )

    set_refresh_cookie(response, raw_new, expires_at)

    return TokenResponse(
        access_token=access_token,
        expires_in=_settings.security.access_token_expire_minutes * 60,
    )


@router.get("/me", response_model=MeResponse)
async def me_endpoint(
    ctx: UserContext = Depends(auth_dep),
    db: AsyncSession = Depends(get_db),
) -> MeResponse:
    user = await get_user_by_id(str(ctx.user_id), db)
    return MeResponse(
        user=UserResponse(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            is_active=user.is_active,
            is_verified=user.is_verified,
        ),
        workspace_id="" if ctx.workspace_id == __import__('uuid').UUID(int=0) else str(ctx.workspace_id),
        roles=ctx.roles,
        permissions=sorted(ctx.permissions),
    )


@router.post("/select-workspace", response_model=TokenResponse)
async def select_workspace_endpoint(
    body: SelectWorkspaceRequest,
    ctx: UserContext = Depends(auth_dep),
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    access_token = await select_workspace(
        user_id=str(ctx.user_id),
        workspace_id=body.workspace_id,
        db=db,
    )
    return TokenResponse(
        access_token=access_token,
        expires_in=_settings.security.access_token_expire_minutes * 60,
    )


@router.post("/change-password", response_model=MessageResponse)
async def change_password_endpoint(
    body: ChangePasswordRequest,
    ctx: UserContext = Depends(auth_dep),
    db: AsyncSession = Depends(get_db),
) -> MessageResponse:
    await change_password(
        str(ctx.user_id),
        body.current_password,
        body.new_password,
        db,
    )
    return MessageResponse(message="Password changed successfully.")
