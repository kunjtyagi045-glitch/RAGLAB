"""
User management endpoints.

GET   /api/v1/users          — list users in workspace (admin/manager)
PATCH /api/v1/users/{id}     — update user (admin or self)
POST  /api/v1/users/{id}/roles — assign role
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.api.schemas import AssignRoleRequest, MessageResponse, UserResponse
from src.authorization.permission_checker import require_permission
from src.core.dependencies import get_current_user_context
from src.core.exceptions import PermissionDeniedError
from src.core.schemas import UserContext
from src.database.database import get_db
from src.database.models import User, WorkspaceMember
from src.users.role_service import assign_role
from src.users.user_service import get_user_by_id

router = APIRouter(prefix="/api/v1/users", tags=["users"])


class UpdateUserRequest(BaseModel):
    full_name: str | None = None
    is_active: bool | None = None


@router.get("", response_model=list[UserResponse])
async def list_users_endpoint(
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> list[UserResponse]:
    require_permission(ctx, "users:read")

    result = await db.execute(
        select(User)
        .join(WorkspaceMember, WorkspaceMember.user_id == User.id)
        .where(WorkspaceMember.workspace_id == str(ctx.workspace_id))
    )
    users = result.scalars().all()
    return [
        UserResponse(
            id=u.id,
            email=u.email,
            full_name=u.full_name,
            is_active=u.is_active,
            is_verified=u.is_verified,
        )
        for u in users
    ]


@router.get("/search", response_model=UserResponse | None)
async def search_user_endpoint(
    email: str = Query(..., description="Email to search"),
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> UserResponse | None:
    require_permission(ctx, "users:manage")
    result = await db.execute(select(User).where(User.email == email.strip().lower()))
    user = result.scalar_one_or_none()
    if not user:
        return None
    return UserResponse(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        is_active=user.is_active,
        is_verified=user.is_verified,
    )


@router.patch("/{user_id}", response_model=UserResponse)
async def update_user_endpoint(
    user_id: str,
    body: UpdateUserRequest,
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> UserResponse:
    # Users can update their own profile; admins can update others
    is_self = str(ctx.user_id) == user_id
    if not is_self:
        require_permission(ctx, "users:manage")

    user = await get_user_by_id(user_id, db)

    if body.full_name is not None:
        user.full_name = body.full_name.strip()

    if body.is_active is not None:
        # Only admins can deactivate accounts
        if not is_self:
            require_permission(ctx, "users:manage")
        user.is_active = body.is_active

    return UserResponse(
        id=user.id,
        email=user.email,
        full_name=user.full_name,
        is_active=user.is_active,
        is_verified=user.is_verified,
    )


@router.post("/{user_id}/roles", response_model=MessageResponse)
async def assign_role_endpoint(
    user_id: str,
    body: AssignRoleRequest,
    ctx: UserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
) -> MessageResponse:
    require_permission(ctx, "roles:manage")

    # Users cannot assign roles to themselves
    if str(ctx.user_id) == user_id:
        raise PermissionDeniedError("Users cannot assign roles to themselves.")

    await assign_role(
        user_id=user_id,
        role_id=body.role_id,
        workspace_id=body.workspace_id,
        assigned_by=str(ctx.user_id),
        db=db,
    )
    return MessageResponse(message="Role assigned successfully.")
