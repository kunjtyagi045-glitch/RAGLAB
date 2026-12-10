"""
Role and permission management service.
"""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.authorization.rbac import SYSTEM_ROLES
from src.core.exceptions import PermissionDeniedError, RoleNotFoundError
from src.database.models import Permission, Role, RolePermission, UserRole
from src.utils.logger import get_logger

logger = get_logger(__name__)


async def seed_permissions(db: AsyncSession) -> dict[str, str]:
    """
    Ensure all canonical permissions exist in the DB.
    Returns a mapping of permission_name -> permission_id.
    Safe to call multiple times (idempotent).
    """
    from src.authorization.rbac import ALL_PERMISSIONS

    perm_map: dict[str, str] = {}
    for name in ALL_PERMISSIONS:
        result = await db.execute(select(Permission).where(Permission.name == name))
        perm = result.scalar_one_or_none()
        if not perm:
            perm = Permission(id=str(uuid.uuid4()), name=name)
            db.add(perm)
            await db.flush()
        perm_map[name] = perm.id
    return perm_map


async def seed_default_roles(workspace_id: str, db: AsyncSession) -> dict[str, str]:
    """
    Create the 4 default system roles for a new workspace and assign their permissions.
    Returns mapping of role_name -> role_id.
    Safe to call multiple times (idempotent).
    """
    from src.authorization.rbac import DEFAULT_ROLE_PERMISSIONS

    perm_map = await seed_permissions(db)
    role_map: dict[str, str] = {}

    for role_name, perm_names in DEFAULT_ROLE_PERMISSIONS.items():
        result = await db.execute(
            select(Role).where(Role.workspace_id == workspace_id, Role.name == role_name)
        )
        role = result.scalar_one_or_none()
        if not role:
            role = Role(
                id=str(uuid.uuid4()),
                workspace_id=workspace_id,
                name=role_name,
                is_system=True,
            )
            db.add(role)
            await db.flush()

        # Assign permissions not yet attached
        for perm_name in perm_names:
            perm_id = perm_map[perm_name]
            exists = await db.execute(
                select(RolePermission).where(
                    RolePermission.role_id == role.id,
                    RolePermission.permission_id == perm_id,
                )
            )
            if not exists.scalar_one_or_none():
                db.add(RolePermission(
                    id=str(uuid.uuid4()),
                    role_id=role.id,
                    permission_id=perm_id,
                ))

        role_map[role_name] = role.id

    return role_map


async def assign_role(
    user_id: str,
    role_id: str,
    workspace_id: str,
    assigned_by: str,
    db: AsyncSession,
) -> UserRole:
    """
    Assign a role to a user in a workspace.
    The assignor cannot grant a role they don't hold (checked at API layer).
    Users cannot assign themselves roles (enforced: assigned_by != user_id for privileged roles).
    """
    result = await db.execute(select(Role).where(Role.id == role_id))
    role = result.scalar_one_or_none()
    if not role:
        raise RoleNotFoundError(f"Role '{role_id}' not found.")

    # Users cannot assign themselves admin
    if user_id == assigned_by and role.name == "admin":
        raise PermissionDeniedError("Users cannot assign themselves the admin role.")

    existing = await db.execute(
        select(UserRole).where(
            UserRole.user_id == user_id,
            UserRole.role_id == role_id,
            UserRole.workspace_id == workspace_id,
        )
    )
    if existing.scalar_one_or_none():
        return existing.scalar_one()  # idempotent

    user_role = UserRole(
        id=str(uuid.uuid4()),
        user_id=user_id,
        role_id=role_id,
        workspace_id=workspace_id,
        assigned_by=assigned_by,
    )
    db.add(user_role)
    logger.info(
        "role.assigned",
        user_id=user_id,
        role=role.name,
        workspace_id=workspace_id,
        assigned_by=assigned_by,
    )
    return user_role
