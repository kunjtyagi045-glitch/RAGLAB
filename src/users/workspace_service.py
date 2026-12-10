"""
Workspace creation, membership, and permission-version management.
"""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.exceptions import WorkspaceAlreadyExistsError, WorkspaceNotFoundError
from src.database.models import Workspace, WorkspaceMember
from src.utils.logger import get_logger

logger = get_logger(__name__)


async def create_workspace(
    name: str,
    slug: str,
    owner_id: str,
    db: AsyncSession,
    description: str | None = None,
) -> Workspace:
    existing = await db.execute(select(Workspace).where(Workspace.slug == slug))
    if existing.scalar_one_or_none():
        raise WorkspaceAlreadyExistsError(f"Workspace slug '{slug}' already exists.")

    workspace = Workspace(
        id=str(uuid.uuid4()),
        name=name.strip(),
        slug=slug.strip().lower(),
        description=description,
    )
    db.add(workspace)
    await db.flush()

    # Owner is automatically a member
    member = WorkspaceMember(
        id=str(uuid.uuid4()),
        workspace_id=workspace.id,
        user_id=owner_id,
    )
    db.add(member)

    logger.info("workspace.created", workspace_id=workspace.id, owner_id=owner_id)
    return workspace


async def add_member(
    workspace_id: str,
    user_id: str,
    db: AsyncSession,
) -> WorkspaceMember:
    workspace = await get_workspace(workspace_id, db)

    existing = await db.execute(
        select(WorkspaceMember).where(
            WorkspaceMember.workspace_id == workspace_id,
            WorkspaceMember.user_id == user_id,
        )
    )
    existing_row = existing.scalar_one_or_none()
    if existing_row:
        return existing_row

    member = WorkspaceMember(
        id=str(uuid.uuid4()),
        workspace_id=workspace_id,
        user_id=user_id,
    )
    db.add(member)
    await bump_permission_version(workspace, db)
    logger.info("workspace.member_added", workspace_id=workspace_id, user_id=user_id)
    return member


async def get_workspace(workspace_id: str, db: AsyncSession) -> Workspace:
    result = await db.execute(select(Workspace).where(Workspace.id == workspace_id))
    workspace = result.scalar_one_or_none()
    if not workspace:
        raise WorkspaceNotFoundError(f"Workspace '{workspace_id}' not found.")
    return workspace


async def bump_permission_version(workspace: Workspace, db: AsyncSession) -> None:
    """
    Increment the workspace permission_version.
    Called whenever roles, ACLs, or membership changes.
    This invalidates all cache entries scoped to this workspace.
    """
    workspace.permission_version += 1
    logger.info(
        "workspace.permission_version_bumped",
        workspace_id=workspace.id,
        new_version=workspace.permission_version,
    )
