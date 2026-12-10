"""
Core authentication flow: register, login, logout, refresh, current-user.

Refresh token rotation:
1. Client sends raw refresh token (from HTTP-only cookie).
2. We hash it and look it up in the DB.
3. If found and not revoked: issue a new access token + new refresh token,
   revoke the old one, keep the same family.
4. If the old token is already revoked (reuse detected): revoke the entire
   family — this invalidates ALL sessions from that login event (token theft response).
5. Expired tokens: DB cleanup handled separately; treated as invalid here.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.auth.jwt_handler import (
    create_access_token,
    decode_access_token,
    generate_refresh_token,
    hash_refresh_token,
    new_token_family,
    refresh_token_expiry,
)
from src.authorization.permission_checker import resolve_user_permissions, resolve_user_roles
from src.core.exceptions import (
    AccountDisabledError,
    AuthenticationError,
    TokenExpiredError,
    TokenInvalidError,
)
from src.core.schemas import UserContext
from src.database.models import RefreshToken, User
from src.users.user_service import authenticate_user, create_user, get_user_by_id
from src.utils.logger import get_logger

logger = get_logger(__name__)


# ── Register ──────────────────────────────────────────────────────────────────

async def register(
    email: str,
    password: str,
    full_name: str,
    db: AsyncSession,
) -> tuple[User, str]:
    """Create a new user and a default workspace. Returns (user, workspace_id)."""
    from src.users.workspace_service import create_workspace
    from src.users.role_service import seed_default_roles

    user = await create_user(email, password, full_name, db)
    await db.flush()

    # Derive a unique slug from the email local part
    slug_base = email.split("@")[0].lower().replace(".", "-").replace("_", "-")
    slug = f"{slug_base}-{str(user.id)[:8]}"
    workspace = await create_workspace(
        name=f"{full_name}'s Workspace",
        slug=slug,
        owner_id=str(user.id),
        db=db,
    )
    await db.flush()
    role_map = await seed_default_roles(workspace.id, db)
    await db.flush()

    # Assign admin role to the workspace owner directly (bypasses self-assign guard)
    from src.database.models import UserRole
    admin_role_id = role_map.get("admin")
    if admin_role_id:
        db.add(UserRole(
            id=str(uuid.uuid4()),
            user_id=str(user.id),
            role_id=admin_role_id,
            workspace_id=str(workspace.id),
            assigned_by=str(user.id),
        ))

    logger.info("auth.register_success", user_id=user.id, workspace_id=workspace.id)
    return user, str(workspace.id)


# ── Login ─────────────────────────────────────────────────────────────────────

async def login(
    email: str,
    password: str,
    workspace_id: str,
    db: AsyncSession,
    user_agent: str | None = None,
    ip_address: str | None = None,
) -> tuple[str, str, datetime]:
    """
    Authenticate and issue tokens.
    Returns (access_token, raw_refresh_token, refresh_expires_at).
    """
    from src.security.login_guard import (
        check_login_allowed,
        record_login_failure,
        record_login_success,
    )

    await check_login_allowed(email)

    try:
        user = await authenticate_user(email, password, db)
    except Exception:
        await record_login_failure(email)
        raise

    await record_login_success(email)

    roles = await resolve_user_roles(user.id, workspace_id, db)
    permissions = list(await resolve_user_permissions(user.id, workspace_id, db))

    access_token = create_access_token(user.id, workspace_id, roles, permissions)
    raw_refresh, refresh_hash = generate_refresh_token()
    expires_at = refresh_token_expiry()
    family = new_token_family()

    db.add(RefreshToken(
        id=str(uuid.uuid4()),
        user_id=user.id,
        token_hash=refresh_hash,
        family=family,
        expires_at=expires_at,
        user_agent=user_agent,
        ip_address=ip_address,
    ))

    logger.info("auth.login_success", user_id=user.id, workspace_id=workspace_id)
    return access_token, raw_refresh, expires_at


# ── Select Workspace ──────────────────────────────────────────────────────────

async def select_workspace(
    user_id: str,
    workspace_id: str,
    db: AsyncSession,
) -> str:
    """
    Issue a new workspace-scoped access token for an already-authenticated user.
    Verifies the user is a member of the workspace before issuing the token.
    """
    from sqlalchemy import select as sa_select
    from src.database.models import WorkspaceMember

    membership = await db.execute(
        sa_select(WorkspaceMember).where(
            WorkspaceMember.user_id == user_id,
            WorkspaceMember.workspace_id == workspace_id,
        )
    )
    if not membership.scalar_one_or_none():
        raise AuthenticationError("User is not a member of this workspace.")

    roles = await resolve_user_roles(user_id, workspace_id, db)
    permissions = list(await resolve_user_permissions(user_id, workspace_id, db))
    access_token = create_access_token(user_id, workspace_id, roles, permissions)
    logger.info("auth.workspace_selected", user_id=user_id, workspace_id=workspace_id)
    return access_token


# ── Refresh ───────────────────────────────────────────────────────────────────

async def refresh_tokens(
    raw_refresh_token: str,
    workspace_id: str,
    db: AsyncSession,
    user_agent: str | None = None,
    ip_address: str | None = None,
) -> tuple[str, str, datetime]:
    """
    Rotate refresh tokens and issue a new access token.
    Returns (new_access_token, new_raw_refresh_token, new_expires_at).
    """
    token_hash = hash_refresh_token(raw_refresh_token)
    now = datetime.now(tz=timezone.utc)

    result = await db.execute(
        select(RefreshToken).where(RefreshToken.token_hash == token_hash)
    )
    stored = result.scalar_one_or_none()

    if not stored:
        raise TokenInvalidError("Refresh token not found.")

    if stored.expires_at.replace(tzinfo=timezone.utc) < now:
        raise TokenExpiredError("Refresh token has expired.")

    if stored.is_revoked:
        # Token reuse detected — revoke the entire family
        await _revoke_family(stored.family, db)
        logger.warning(
            "auth.refresh_token_reuse_detected",
            family=stored.family,
            user_id=stored.user_id,
        )
        raise TokenInvalidError("Refresh token has already been used. All sessions revoked.")

    # Revoke the current token
    stored.is_revoked = True

    # Verify user is still active
    user = await get_user_by_id(stored.user_id, db)
    if not user.is_active:
        raise AccountDisabledError("Account has been deactivated.")

    # Issue new tokens in the same family
    roles = await resolve_user_roles(user.id, workspace_id, db)
    permissions = list(await resolve_user_permissions(user.id, workspace_id, db))
    access_token = create_access_token(user.id, workspace_id, roles, permissions)
    raw_new, new_hash = generate_refresh_token()
    expires_at = refresh_token_expiry()

    db.add(RefreshToken(
        id=str(uuid.uuid4()),
        user_id=user.id,
        token_hash=new_hash,
        family=stored.family,       # same family — reuse tracks the chain
        expires_at=expires_at,
        user_agent=user_agent,
        ip_address=ip_address,
    ))

    logger.info("auth.tokens_refreshed", user_id=user.id, workspace_id=workspace_id)
    return access_token, raw_new, expires_at


# ── Logout ────────────────────────────────────────────────────────────────────

async def logout(raw_refresh_token: str, db: AsyncSession) -> None:
    """Revoke the presented refresh token."""
    token_hash = hash_refresh_token(raw_refresh_token)
    result = await db.execute(
        select(RefreshToken).where(RefreshToken.token_hash == token_hash)
    )
    stored = result.scalar_one_or_none()
    if stored:
        stored.is_revoked = True
        logger.info("auth.logout", user_id=stored.user_id)


# ── Build UserContext from access token ───────────────────────────────────────

async def get_current_user_context(
    access_token: str,
    db: AsyncSession,
) -> UserContext:
    """
    Validate the access token and build a UserContext by re-resolving
    permissions from PostgreSQL.
    JWT claims are used for user_id/workspace_id only — permissions are
    re-fetched from DB to reflect any changes since the token was issued.
    """
    payload = decode_access_token(access_token)
    user_id: str = payload["sub"]
    workspace_id: str = payload["wid"]

    user = await get_user_by_id(user_id, db)
    if not user.is_active:
        raise AccountDisabledError("Account has been deactivated.")

    roles = await resolve_user_roles(user_id, workspace_id, db)
    permissions = await resolve_user_permissions(user_id, workspace_id, db)

    # Fetch workspace permission_version (skip if no workspace scoped yet)
    perm_version = 0
    if workspace_id:
        from sqlalchemy import select as sa_select
        from src.database.models import Workspace
        ws_result = await db.execute(sa_select(Workspace).where(Workspace.id == workspace_id))
        workspace = ws_result.scalar_one_or_none()
        perm_version = workspace.permission_version if workspace else 0

    # workspace_id may be empty string for pre-auth tokens
    ws_uuid = uuid.UUID(workspace_id) if workspace_id else uuid.UUID(int=0)

    # Populate allowed_document_ids for non-manage_all users who have documents:read.
    # Workspace members with documents:read can access all workspace documents.
    allowed_doc_ids: set[uuid.UUID] = set()
    if workspace_id and "documents:read" in permissions and "documents:manage_all" not in permissions:
        from sqlalchemy import select as sa_select2
        from src.database.models import Document
        doc_result = await db.execute(
            sa_select2(Document.id).where(
                Document.workspace_id == workspace_id,
                Document.is_deleted.is_(False),
            )
        )
        allowed_doc_ids = {uuid.UUID(row[0]) if isinstance(row[0], str) else row[0] for row in doc_result.fetchall()}

    return UserContext(
        user_id=uuid.UUID(user_id),
        workspace_id=ws_uuid,
        roles=roles,
        permissions=permissions,
        permission_version=perm_version,
        allowed_document_ids=allowed_doc_ids,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _revoke_family(family: str, db: AsyncSession) -> None:
    """Revoke all refresh tokens belonging to a family (stolen token response)."""
    await db.execute(
        update(RefreshToken)
        .where(RefreshToken.family == family)
        .values(is_revoked=True)
    )


import uuid  # noqa: E402  (needed for UserContext above)
