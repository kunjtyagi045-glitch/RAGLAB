"""
Bootstrap seed — run once after `alembic upgrade head`.

Creates:
  - System permissions (idempotent)
  - Default workspace
  - 4 system roles with correct permissions
  - Admin user (email/password from env or defaults below)
  - Admin role assignment

Environment variables:
  ADMIN_EMAIL     (default: admin@raglab.local)
  ADMIN_PASSWORD  (default: auto-generated, printed to stdout)
  ADMIN_NAME      (default: RAGLab Admin)

Safe to re-run — skips anything that already exists.
"""

from __future__ import annotations

import asyncio
import os
import secrets
import sys
import uuid

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


async def seed() -> None:
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from src.core.config import get_settings
    from src.database.models import User, UserRole
    from src.users.role_service import seed_default_roles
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
            # 1. Create or fetch admin user
            existing = await db.execute(select(User).where(User.email == admin_email))
            user = existing.scalar_one_or_none()
            if not user:
                user = await create_user(admin_email, admin_password, admin_name, db)
                print(f"[seed] Created user: {admin_email}")
                if not os.environ.get("ADMIN_PASSWORD"):
                    print(f"[seed] Auto-generated password: {admin_password}  <-- save this now!")
            else:
                print(f"[seed] User already exists: {admin_email}")

            # 2. Create or fetch default workspace
            from src.database.models import Workspace
            ws_q = await db.execute(
                select(Workspace).where(Workspace.slug == workspace_slug)
            )
            workspace = ws_q.scalar_one_or_none()
            if not workspace:
                workspace = await create_workspace(workspace_name, workspace_slug, user.id, db)
                print(f"[seed] Created workspace: {workspace_slug}")
            else:
                print(f"[seed] Workspace already exists: {workspace_slug}")

            # 3. Seed roles + permissions
            role_map = await seed_default_roles(workspace.id, db)
            print(f"[seed] Roles ready: {list(role_map.keys())}")

            # 4. Assign admin role — direct insert to bypass the self-escalation guard
            #    (intentional: this is the initial bootstrap, not a user action)
            admin_role_id = role_map["admin"]
            existing_role = await db.execute(
                select(UserRole).where(
                    UserRole.user_id == user.id,
                    UserRole.role_id == admin_role_id,
                    UserRole.workspace_id == workspace.id,
                )
            )
            if not existing_role.scalar_one_or_none():
                db.add(UserRole(
                    id=str(uuid.uuid4()),
                    user_id=user.id,
                    role_id=admin_role_id,
                    workspace_id=workspace.id,
                    assigned_by=user.id,
                ))
                print(f"[seed] Assigned admin role to {admin_email}")
            else:
                print(f"[seed] Admin role already assigned to {admin_email}")

            await db.commit()
            print("[seed] Done.")
            print(f"\n{'='*50}")
            print(f"  Login URL : http://localhost:3000")
            print(f"  Email     : {admin_email}")
            if not os.environ.get("ADMIN_PASSWORD"):
                print(f"  Password  : {admin_password}")
            print(f"  Workspace : {workspace.id}")
            print(f"{'='*50}\n")

        except Exception as exc:
            await db.rollback()
            print(f"[seed] ERROR: {exc}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            sys.exit(1)

    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(seed())
