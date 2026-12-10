"""
Workspace endpoints.

POST /api/v1/workspaces               — create workspace
GET  /api/v1/workspaces               — list workspaces for current user
POST /api/v1/workspaces/{id}/members  — add member
"""

from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas import (
    AddMemberRequest,
    AssignRoleByNameRequest,
    CreateWorkspaceRequest,
    MemberResponse,
    MessageResponse,
    WorkspaceResponse,
)
from src.authorization.permission_checker import require_permission
from src.core.dependencies import get_current_user_context
from src.core.schemas import UserContext
from src.database.database import get_db
from sqlalchemy.orm import selectinload
from src.database.models import Role, User, UserRole, Workspace, WorkspaceMember
from src.users.role_service import seed_default_roles
from src.users.workspace_service import add_member, create_workspace

router = APIRouter(prefix="/api/v1/workspaces", tags=["workspaces"])


@router.post("", response_model=WorkspaceResponse, status_code=201)
async def create_workspace_endpoint(
    body: CreateWorkspaceRequest,
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> WorkspaceResponse:
    workspace = await create_workspace(
        name=body.name,
        slug=body.slug,
        owner_id=str(ctx.user_id),
        db=db,
        description=body.description,
    )
    # Seed the 4 default roles for this new workspace
    await seed_default_roles(workspace.id, db)

    return WorkspaceResponse(
        id=workspace.id,
        name=workspace.name,
        slug=workspace.slug,
        description=workspace.description,
        is_active=workspace.is_active,
        permission_version=workspace.permission_version,
    )


@router.get("", response_model=list[WorkspaceResponse])
async def list_workspaces_endpoint(
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> list[WorkspaceResponse]:
    result = await db.execute(
        select(Workspace)
        .join(WorkspaceMember, WorkspaceMember.workspace_id == Workspace.id)
        .where(WorkspaceMember.user_id == str(ctx.user_id), Workspace.is_active == True)
    )
    workspaces = result.scalars().all()
    return [
        WorkspaceResponse(
            id=w.id,
            name=w.name,
            slug=w.slug,
            description=w.description,
            is_active=w.is_active,
            permission_version=w.permission_version,
        )
        for w in workspaces
    ]


@router.post("/{workspace_id}/members", response_model=MessageResponse)
async def add_member_endpoint(
    workspace_id: str,
    body: AddMemberRequest,
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> MessageResponse:
    require_permission(ctx, "users:manage")
    await add_member(workspace_id, body.user_id, db)
    return MessageResponse(message="Member added successfully.")


@router.get("/{workspace_id}/members", response_model=list[MemberResponse])
async def list_members_endpoint(
    workspace_id: str,
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> list[MemberResponse]:
    require_permission(ctx, "users:read")
    members_result = await db.execute(
        select(WorkspaceMember).where(WorkspaceMember.workspace_id == workspace_id)
    )
    members = members_result.scalars().all()

    response = []
    for m in members:
        user_result = await db.execute(select(User).where(User.id == m.user_id))
        user = user_result.scalar_one_or_none()
        if not user:
            continue
        roles_result = await db.execute(
            select(Role).join(UserRole, UserRole.role_id == Role.id).where(
                UserRole.user_id == m.user_id,
                UserRole.workspace_id == workspace_id,
            )
        )
        roles = [r.name for r in roles_result.scalars().all()]
        response.append(MemberResponse(
            user_id=str(user.id),
            email=user.email,
            full_name=user.full_name,
            roles=roles,
        ))
    return response


@router.put("/{workspace_id}/members/{user_id}/role", response_model=MessageResponse)
async def assign_role_endpoint(
    workspace_id: str,
    user_id: str,
    body: AssignRoleByNameRequest,
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> MessageResponse:
    require_permission(ctx, "roles:manage")

    role_result = await db.execute(
        select(Role).where(Role.workspace_id == workspace_id, Role.name == body.role_name)
    )
    role = role_result.scalar_one_or_none()
    if not role:
        from fastapi import HTTPException
        raise HTTPException(status_code=404, detail=f"Role '{body.role_name}' not found in workspace.")

    # Remove existing roles for this user in workspace
    await db.execute(
        UserRole.__table__.delete().where(
            UserRole.workspace_id == workspace_id,
            UserRole.user_id == user_id,
        )
    )
    import uuid as _uuid
    db.add(UserRole(
        id=str(_uuid.uuid4()),
        user_id=user_id,
        role_id=role.id,
        workspace_id=workspace_id,
        assigned_by=str(ctx.user_id),
    ))
    # Bump permission_version so cached tokens get invalidated
    from src.users.workspace_service import bump_permission_version, get_workspace
    ws = await get_workspace(workspace_id, db)
    await bump_permission_version(ws, db)
    await db.commit()
    return MessageResponse(message=f"Role '{body.role_name}' assigned successfully.")
