"""
Role-Based Access Control definitions.

Default workspace roles and their permission sets.
These are seeded into the DB by scripts/seed_admin.py on first run.
Custom roles can be created per-workspace via the API.

Permission names follow the pattern: resource:action
"""

from __future__ import annotations

# ── All available permissions ─────────────────────────────────────────────────

ALL_PERMISSIONS: list[str] = [
    "users:read",
    "users:manage",
    "roles:manage",
    "workspaces:manage",
    "documents:create",
    "documents:read",
    "documents:update",
    "documents:delete",
    "documents:share",
    "documents:manage_all",
    "chat:query",
    "evaluation:run",
    "analytics:read",
    "audit:read",
]

# ── Default role → permissions mapping ────────────────────────────────────────

DEFAULT_ROLE_PERMISSIONS: dict[str, list[str]] = {
    "admin": [
        "users:read",
        "users:manage",
        "roles:manage",
        "workspaces:manage",
        "documents:create",
        "documents:read",
        "documents:update",
        "documents:delete",
        "documents:share",
        "documents:manage_all",
        "chat:query",
        "evaluation:run",
        "analytics:read",
        "audit:read",
    ],
    "manager": [
        "users:read",
        "documents:create",
        "documents:read",
        "documents:update",
        "documents:delete",
        "documents:share",
        "chat:query",
        "evaluation:run",
        "analytics:read",
    ],
    "employee": [
        "documents:create",
        "documents:read",
        "documents:update",
        "documents:delete",
        "chat:query",
    ],
    "guest": [
        "documents:read",
        "chat:query",
    ],
}

# System roles cannot be deleted or renamed
SYSTEM_ROLES: set[str] = {"admin", "manager", "employee", "guest"}


def get_default_permissions(role_name: str) -> list[str]:
    """Return the permission list for a default role, or empty list for custom roles."""
    return DEFAULT_ROLE_PERMISSIONS.get(role_name, [])
