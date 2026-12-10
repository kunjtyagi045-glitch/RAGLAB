"""
Seed the first admin user, default workspace, and system roles.

Run once on a fresh database:
    docker compose exec backend python scripts/seed_admin.py

Environment variables required:
    DATABASE_URL
    ADMIN_EMAIL     (default: admin@raglab.local)
    ADMIN_PASSWORD  (default: printed to stdout — change immediately)
    ADMIN_NAME      (default: RAGLab Admin)
    WORKSPACE_NAME  (default: Default Workspace)
    WORKSPACE_SLUG  (default: default)
"""

from __future__ import annotations

import asyncio
import os
import secrets
import sys

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def seed() -> None:
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from src.core.config import get_settings
    from src.users.role_service import assign_role, seed_default_roles
    from src.users.user_service import create_user
    from src.users.workspace_service import create_workspace

    settings = get_settings()

    admin_email = os.environ.get("ADMIN_EMAIL", "admin@raglab.local")
    admin_password = os.environ.get("ADMIN_PASSWORD", "") or secrets.token_urlsafe(16)
    admin_name = os.environ.get("ADMIN_NAME", "RAGLab Admin")
    workspace_name = os.environ.get("WORKSPACE_NAME", "Default Workspace")
    workspace_slug = os.environ.get("WORKSPACE_SLUG", "default")

    engine = create_async_engine(settings.database_url, echo=False)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)

    async with session_factory() as db:
        try:
            # 1. Create admin user
            user = await create_user(admin_email, admin_password, admin_name, db)
            print(f"[seed] Created admin user: {admin_email}")
            if not os.environ.get("ADMIN_PASSWORD"):
                print(f"[seed] Generated password: {admin_password}  <-- change this immediately!")

            # 2. Create default workspace
            workspace = await create_workspace(workspace_name, workspace_slug, user.id, db)
            print(f"[seed] Created workspace: {workspace_slug} ({workspace.id})")

            # 3. Seed all 4 default system roles
            role_map = await seed_default_roles(workspace.id, db)
            print(f"[seed] Seeded roles: {list(role_map.keys())}")

            # 4. Assign admin role to the admin user
            await assign_role(
                user_id=user.id,
                role_id=role_map["admin"],
                workspace_id=workspace.id,
                assigned_by=user.id,   # self-assignment is allowed for the seed script only
                db=db,
            )
            print(f"[seed] Assigned 'admin' role to {admin_email}")

            await db.commit()
            print("[seed] Done. Database seeded successfully.")

        except Exception as exc:
            await db.rollback()
            print(f"[seed] ERROR: {exc}", file=sys.stderr)
            sys.exit(1)

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(seed())
