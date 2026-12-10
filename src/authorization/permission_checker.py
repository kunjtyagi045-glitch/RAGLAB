"""
Permission checking — the single authoritative gate for all access decisions.

Every backend operation that touches a protected resource calls require_permission()
or one of the document-level helpers BEFORE doing any work.

Design:
- PostgreSQL is the authoritative source. No trust in JWT claims alone.
- Default deny: if no explicit grant exists, access is denied.
- Deny entries override allow entries.
- Workspace membership is checked before document-level ACLs.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.exceptions import PermissionDeniedError, WorkspaceMembershipError
from src.core.schemas import UserContext
from src.database.models import DocumentACL, WorkspaceMember
from src.utils.logger import get_logger

logger = get_logger(__name__)


async def require_workspace_member(
    user_id: str,
    workspace_id: str,
    db: AsyncSession,
) -> None:
    """
    Raise WorkspaceMembershipError if the user is not an active member
    of the workspace. Must be called before any document-level check.
    """
    result = await db.execute(
        select(WorkspaceMember).where(
            WorkspaceMember.workspace_id == workspace_id,
            WorkspaceMember.user_id == user_id,
        )
    )
    if result.scalar_one_or_none() is None:
        logger.warning(
            "access.workspace_membership_denied",
            user_id=user_id,
            workspace_id=workspace_id,
        )
        raise WorkspaceMembershipError("User is not a member of this workspace.")


def require_permission(ctx: UserContext, permission: str) -> None:
    """
    Check that the UserContext holds the required permission.
    Raises PermissionDeniedError — never returns False silently.

    Call this for RBAC-level checks (e.g. 'documents:create').
    Document-level ACL checks use check_document_permission() below.
    """
    # documents:manage_all is a superset of all documents:* permissions
    if permission.startswith("documents:") and "documents:manage_all" in ctx.permissions:
        return
    if permission not in ctx.permissions:
        logger.warning(
            "access.permission_denied",
            user_id=str(ctx.user_id),
            workspace_id=str(ctx.workspace_id),
            required=permission,
            held=list(ctx.permissions),
        )
        raise PermissionDeniedError(f"Permission '{permission}' is required.")


async def check_document_permission(
    user_id: str,
    document_id: str,
    permission_type: str,   # read | update | delete | share
    user_roles: list[str],
    db: AsyncSession,
) -> bool:
    """
    Evaluate document-level ACL for a user.

    Resolution order:
    1. Explicit deny for user → deny immediately.
    2. Explicit deny for any of the user's roles → deny.
    3. Explicit allow for user → allow.
    4. Explicit allow for any of the user's roles → allow.
    5. No matching entry → deny (default deny).

    Returns True if access is granted.
    Raises PermissionDeniedError if denied.
    """
    result = await db.execute(
        select(DocumentACL).where(
            DocumentACL.document_id == document_id,
            DocumentACL.permission_type == permission_type,
        )
    )
    acl_entries = result.scalars().all()

    # Separate deny and allow entries
    user_denied = False
    role_denied = False
    user_allowed = False
    role_allowed = False

    for entry in acl_entries:
        if entry.grantee_type == "user" and entry.grantee_id == user_id:
            if entry.is_deny:
                user_denied = True
            else:
                user_allowed = True
        elif entry.grantee_type == "role" and entry.grantee_id in user_roles:
            if entry.is_deny:
                role_denied = True
            else:
                role_allowed = True

    # Explicit deny always wins
    if user_denied or role_denied:
        logger.warning(
            "access.document_acl_denied",
            user_id=user_id,
            document_id=document_id,
            permission_type=permission_type,
        )
        raise PermissionDeniedError("Access denied.")

    if user_allowed or role_allowed:
        return True

    # Default deny
    raise PermissionDeniedError("Access denied.")


async def resolve_user_permissions(
    user_id: str,
    workspace_id: str,
    db: AsyncSession,
) -> set[str]:
    """
    Resolve all permissions a user holds in a workspace by joining
    user_roles → role_permissions → permissions.
    Returns a set of permission name strings.
    """
    if not workspace_id:
        return set()
    from sqlalchemy import text

    sql = text("""
        SELECT DISTINCT p.name
        FROM user_roles ur
        JOIN role_permissions rp ON rp.role_id = ur.role_id
        JOIN permissions p ON p.id = rp.permission_id
        WHERE ur.user_id = :user_id
          AND ur.workspace_id = :workspace_id
    """)
    result = await db.execute(sql, {"user_id": user_id, "workspace_id": workspace_id})
    return {row[0] for row in result.fetchall()}


async def resolve_user_roles(
    user_id: str,
    workspace_id: str,
    db: AsyncSession,
) -> list[str]:
    """Return role names the user holds in a workspace."""
    if not workspace_id:
        return []
    from sqlalchemy import text

    sql = text("""
        SELECT r.name
        FROM user_roles ur
        JOIN roles r ON r.id = ur.role_id
        WHERE ur.user_id = :user_id
          AND ur.workspace_id = :workspace_id
    """)
    result = await db.execute(sql, {"user_id": user_id, "workspace_id": workspace_id})
    return [row[0] for row in result.fetchall()]
