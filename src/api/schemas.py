"""
API-layer Pydantic schemas (request/response bodies).
Separate from src/core/schemas.py which holds internal domain types.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field, field_validator

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# ── Auth ──────────────────────────────────────────────────────────────────────

class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str = Field(min_length=8, max_length=128)
    full_name: str = Field(min_length=1, max_length=255)

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        v = v.strip().lower()
        if not _EMAIL_RE.match(v):
            raise ValueError("Invalid email address.")
        return v

    @field_validator("password")
    @classmethod
    def password_complexity(cls, v: str) -> str:
        if not any(c.isupper() for c in v):
            raise ValueError("Password must contain at least one uppercase letter.")
        if not any(c.isdigit() for c in v):
            raise ValueError("Password must contain at least one digit.")
        return v


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    password: str
    workspace_id: str = Field(default="", description="Optional workspace to log into.")

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: str) -> str:
        return v.strip().lower()


class SelectWorkspaceRequest(BaseModel):
    workspace_id: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int = Field(description="Seconds until access token expires.")


class UserResponse(BaseModel):
    id: str
    email: str
    full_name: str
    is_active: bool
    is_verified: bool
    workspace_id: str | None = None


class MeResponse(BaseModel):
    user: UserResponse
    workspace_id: str
    roles: list[str]
    permissions: list[str]


class ChangePasswordRequest(BaseModel):
    current_password: str
    new_password: str = Field(min_length=8, max_length=128)

    @field_validator("new_password")
    @classmethod
    def password_complexity(cls, v: str) -> str:
        if not any(c.isupper() for c in v):
            raise ValueError("Password must contain at least one uppercase letter.")
        if not any(c.isdigit() for c in v):
            raise ValueError("Password must contain at least one digit.")
        return v


# ── Workspaces ────────────────────────────────────────────────────────────────

class CreateWorkspaceRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    slug: str = Field(min_length=1, max_length=255, pattern=r"^[a-z0-9\-]+$")
    description: str | None = None


class WorkspaceResponse(BaseModel):
    id: str
    name: str
    slug: str
    description: str | None
    is_active: bool
    permission_version: int


class AddMemberRequest(BaseModel):
    user_id: str


class MemberResponse(BaseModel):
    user_id: str
    email: str
    full_name: str
    roles: list[str]


class AssignRoleByNameRequest(BaseModel):
    role_name: str


# ── Roles ─────────────────────────────────────────────────────────────────────

class AssignRoleRequest(BaseModel):
    role_id: str
    workspace_id: str


class RoleResponse(BaseModel):
    id: str
    name: str
    workspace_id: str
    is_system: bool
    permissions: list[str] = []


# ── Generic ───────────────────────────────────────────────────────────────────

class MessageResponse(BaseModel):
    message: str
