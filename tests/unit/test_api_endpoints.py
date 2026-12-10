"""
Endpoint tests for Phase 10: Auth, Users, Workspaces, Documents.

All external services are mocked — no DB, Redis, or file I/O required.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.core.schemas import UserContext

# ── Helpers ──────────────────────────────────────────────────────────────────

def _ws_id():
    return str(uuid.uuid4())


def _user_id():
    return str(uuid.uuid4())


_ALL_PERMS = ["documents:create", "documents:read", "documents:delete",
              "users:read", "users:manage", "roles:manage", "workspaces:manage", "chat:query"]


def _make_ctx(permissions: list[str] | None = None, user_id: str | None = None, workspace_id: str | None = None):
    uid = user_id or _user_id()
    wid = workspace_id or _ws_id()
    # Use `is not None` so an explicit empty list actually means no permissions
    perm_set = set(permissions if permissions is not None else _ALL_PERMS)
    return UserContext(
        user_id=uuid.UUID(uid),
        workspace_id=uuid.UUID(wid),
        roles=["manager"],
        permissions=perm_set,
        permission_version=1,
    )


def _mock_user(user_id: str | None = None, email: str = "test@example.com"):
    u = MagicMock()
    u.id = user_id or _user_id()
    u.email = email
    u.full_name = "Test User"
    u.is_active = True
    u.is_verified = False
    return u


def _mock_workspace(workspace_id: str | None = None):
    ws = MagicMock()
    ws.id = workspace_id or _ws_id()
    ws.name = "My Workspace"
    ws.slug = "my-workspace"
    ws.description = "A test workspace"
    ws.is_active = True
    ws.permission_version = 1
    return ws


# ── Auth endpoint tests ───────────────────────────────────────────────────────

class TestAuthRegister:
    def test_register_returns_201(self, app_client):
        mock_user = _mock_user(email="new@example.com")
        with patch("src.api.endpoints.auth.register", new_callable=AsyncMock, return_value=mock_user):
            resp = app_client.post("/api/v1/auth/register", json={
                "email": "new@example.com",
                "password": "TestPass1",
                "full_name": "New User",
            })
        assert resp.status_code == 201
        assert resp.json()["email"] == "new@example.com"

    def test_register_weak_password_returns_422(self, app_client):
        resp = app_client.post("/api/v1/auth/register", json={
            "email": "user@example.com",
            "password": "weak",
            "full_name": "User",
        })
        assert resp.status_code == 422

    def test_register_missing_fields_returns_422(self, app_client):
        resp = app_client.post("/api/v1/auth/register", json={"email": "x@x.com"})
        assert resp.status_code == 422

    def test_register_invalid_email_returns_422(self, app_client):
        resp = app_client.post("/api/v1/auth/register", json={
            "email": "not-an-email",
            "password": "TestPass1",
            "full_name": "User",
        })
        assert resp.status_code == 422


class TestAuthLogin:
    def test_login_returns_200_with_token(self, app_client):
        from datetime import datetime, timezone, timedelta
        future = datetime.now(timezone.utc) + timedelta(days=7)
        with patch("src.api.endpoints.auth.login", new_callable=AsyncMock,
                   return_value=("access.token.here", "raw_refresh_token", future)):
            resp = app_client.post("/api/v1/auth/login", json={
                "email": "user@example.com",
                "password": "TestPass1",
                "workspace_id": _ws_id(),
            })
        assert resp.status_code == 200
        data = resp.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"
        assert "expires_in" in data

    def test_login_missing_workspace_id_returns_422(self, app_client):
        resp = app_client.post("/api/v1/auth/login", json={
            "email": "user@example.com",
            "password": "TestPass1",
        })
        assert resp.status_code == 422


class TestAuthMe:
    def test_me_returns_user_info(self, app_client):
        ctx = _make_ctx()
        mock_user = _mock_user(user_id=str(ctx.user_id))

        from src.core.dependencies import get_current_user_context
        from main import app
        app.dependency_overrides[get_current_user_context] = lambda: ctx

        with patch("src.api.endpoints.auth.get_user_by_id", new_callable=AsyncMock, return_value=mock_user):
            resp = app_client.get("/api/v1/auth/me",
                                  headers={"Authorization": "Bearer fake.token"})

        app.dependency_overrides.clear()
        # Restore db override that conftest set
        from src.database.database import get_db
        from sqlalchemy.ext.asyncio import AsyncSession
        mock_session = MagicMock(spec=AsyncSession)
        mock_session.commit = AsyncMock()
        mock_session.rollback = AsyncMock()
        mock_session.close = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)
        async def _mock_get_db():
            yield mock_session
        app.dependency_overrides[get_db] = _mock_get_db

        assert resp.status_code == 200
        data = resp.json()
        assert "user" in data
        assert "workspace_id" in data
        assert "permissions" in data

    def test_me_no_token_returns_401(self, app_client):
        resp = app_client.get("/api/v1/auth/me")
        assert resp.status_code == 401


class TestAuthLogout:
    def test_logout_returns_200(self, app_client):
        with patch("src.api.endpoints.auth.logout", new_callable=AsyncMock):
            resp = app_client.post("/api/v1/auth/logout")
        assert resp.status_code == 200
        assert "Logged out" in resp.json()["message"]


# ── Workspace endpoint tests ──────────────────────────────────────────────────

class TestWorkspaceEndpoints:
    def _inject_ctx(self, app_client, ctx: UserContext):
        from main import app
        from src.core.dependencies import get_current_user_context
        from src.database.database import get_db
        from sqlalchemy.ext.asyncio import AsyncSession

        # Rebuild db mock since we clear overrides
        mock_session = MagicMock(spec=AsyncSession)
        mock_session.commit = AsyncMock()
        mock_session.rollback = AsyncMock()
        mock_session.close = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        async def _mock_get_db():
            yield mock_session

        app.dependency_overrides[get_current_user_context] = lambda: ctx
        app.dependency_overrides[get_db] = _mock_get_db

    def test_create_workspace_returns_201(self, app_client):
        ctx = _make_ctx()
        self._inject_ctx(app_client, ctx)
        mock_ws = _mock_workspace()

        with (
            patch("src.api.endpoints.workspaces.create_workspace", new_callable=AsyncMock, return_value=mock_ws),
            patch("src.api.endpoints.workspaces.seed_default_roles", new_callable=AsyncMock),
        ):
            resp = app_client.post("/api/v1/workspaces", json={
                "name": "My Workspace",
                "slug": "my-workspace",
                "description": "A test workspace",
            })

        from main import app
        app.dependency_overrides.clear()
        assert resp.status_code == 201
        data = resp.json()
        assert data["name"] == "My Workspace"
        assert data["slug"] == "my-workspace"

    def test_list_workspaces_returns_list(self, app_client):
        ctx = _make_ctx()
        self._inject_ctx(app_client, ctx)
        mock_ws = _mock_workspace()

        # Mock db.execute to return workspaces
        from main import app
        db_mock = MagicMock()
        result_mock = MagicMock()
        result_mock.scalars.return_value.all.return_value = [mock_ws]
        db_mock.execute = AsyncMock(return_value=result_mock)

        async def _override_db():
            yield db_mock

        from src.database.database import get_db
        app.dependency_overrides[get_db] = _override_db

        resp = app_client.get("/api/v1/workspaces")
        app.dependency_overrides.clear()

        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_create_workspace_no_auth_returns_401(self, app_client):
        resp = app_client.post("/api/v1/workspaces", json={
            "name": "WS", "slug": "ws",
        })
        assert resp.status_code == 401

    def test_create_workspace_invalid_slug_returns_422(self, app_client):
        ctx = _make_ctx()
        self._inject_ctx(app_client, ctx)

        resp = app_client.post("/api/v1/workspaces", json={
            "name": "Bad WS",
            "slug": "Bad Slug With Spaces!!",
        })
        from main import app
        app.dependency_overrides.clear()
        assert resp.status_code == 422


# ── Users endpoint tests ──────────────────────────────────────────────────────

class TestUserEndpoints:
    def _inject_ctx(self, app, ctx):
        from src.core.dependencies import get_current_user_context
        from src.database.database import get_db
        from sqlalchemy.ext.asyncio import AsyncSession

        mock_session = MagicMock(spec=AsyncSession)
        mock_session.commit = AsyncMock()
        mock_session.rollback = AsyncMock()
        mock_session.close = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        result_mock = MagicMock()
        result_mock.scalars.return_value.all.return_value = []
        mock_session.execute = AsyncMock(return_value=result_mock)

        async def _mock_db():
            yield mock_session

        app.dependency_overrides[get_current_user_context] = lambda: ctx
        app.dependency_overrides[get_db] = _mock_db
        return mock_session

    def test_list_users_requires_auth(self, app_client):
        resp = app_client.get("/api/v1/users")
        assert resp.status_code == 401

    def test_list_users_returns_list_for_permitted_user(self, app_client):
        from main import app
        ctx = _make_ctx(permissions=["users:read"])
        self._inject_ctx(app, ctx)

        resp = app_client.get("/api/v1/users", headers={"Authorization": "Bearer fake"})
        app.dependency_overrides.clear()
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_patch_user_self_no_permission_needed(self, app_client):
        from main import app
        uid = _user_id()
        ctx = _make_ctx(permissions=[], user_id=uid)
        mock_user = _mock_user(user_id=uid)
        self._inject_ctx(app, ctx)

        with patch("src.api.endpoints.users.get_user_by_id",
                   new_callable=AsyncMock, return_value=mock_user):
            resp = app_client.patch(
                f"/api/v1/users/{uid}",
                json={"full_name": "New Name"},
                headers={"Authorization": "Bearer fake"},
            )
        app.dependency_overrides.clear()
        assert resp.status_code == 200

    def test_patch_other_user_requires_manage_permission(self, app_client):
        from main import app
        ctx = _make_ctx(permissions=[])  # no users:manage
        other_uid = _user_id()
        self._inject_ctx(app, ctx)

        resp = app_client.patch(
            f"/api/v1/users/{other_uid}",
            json={"full_name": "New Name"},
            headers={"Authorization": "Bearer fake"},
        )
        app.dependency_overrides.clear()
        assert resp.status_code == 403

    def test_assign_role_to_self_forbidden(self, app_client):
        from main import app
        uid = _user_id()
        ctx = _make_ctx(permissions=["roles:manage"], user_id=uid)
        self._inject_ctx(app, ctx)

        resp = app_client.post(
            f"/api/v1/users/{uid}/roles",
            json={"role_id": str(uuid.uuid4()), "workspace_id": str(ctx.workspace_id)},
            headers={"Authorization": "Bearer fake"},
        )
        app.dependency_overrides.clear()
        assert resp.status_code == 403


# ── Document endpoint tests ───────────────────────────────────────────────────

class TestDocumentEndpoints:
    def _inject_ctx_and_workspace(self, app, ctx, workspace_id):
        from src.core.dependencies import get_current_user_context
        from src.database.database import get_db
        from sqlalchemy.ext.asyncio import AsyncSession

        mock_session = MagicMock(spec=AsyncSession)
        mock_session.commit = AsyncMock()
        mock_session.rollback = AsyncMock()
        mock_session.close = AsyncMock()
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock(return_value=False)

        # Workspace membership check
        ws_member = MagicMock()
        result_mock = MagicMock()
        result_mock.scalar_one_or_none.return_value = ws_member
        mock_session.execute = AsyncMock(return_value=result_mock)

        async def _mock_db():
            yield mock_session

        app.dependency_overrides[get_current_user_context] = lambda: ctx
        app.dependency_overrides[get_db] = _mock_db
        return mock_session

    def test_list_documents_requires_auth(self, app_client):
        ws_id = _ws_id()
        resp = app_client.get(f"/api/v1/workspaces/{ws_id}/documents")
        assert resp.status_code == 401

    def test_list_documents_returns_list(self, app_client):
        from main import app
        ws_id = _ws_id()
        ctx = _make_ctx(permissions=["documents:read"],
                        workspace_id=ws_id)
        self._inject_ctx_and_workspace(app, ctx, ws_id)

        with patch(
            "src.api.endpoints.documents.DocumentRepository.list_by_workspace",
            new_callable=AsyncMock, return_value=[],
        ):
            resp = app_client.get(
                f"/api/v1/workspaces/{ws_id}/documents",
                headers={"Authorization": "Bearer fake"},
            )
        app.dependency_overrides.clear()
        assert resp.status_code == 200
        assert isinstance(resp.json(), list)

    def test_get_document_not_found_returns_404(self, app_client):
        from main import app
        ws_id = _ws_id()
        ctx = _make_ctx(permissions=["documents:read"], workspace_id=ws_id)
        self._inject_ctx_and_workspace(app, ctx, ws_id)

        with patch(
            "src.api.endpoints.documents.DocumentRepository.get_by_id",
            new_callable=AsyncMock, return_value=None,
        ):
            resp = app_client.get(
                f"/api/v1/workspaces/{ws_id}/documents/{_user_id()}",
                headers={"Authorization": "Bearer fake"},
            )
        app.dependency_overrides.clear()
        assert resp.status_code == 404

    def test_delete_document_not_found_returns_404(self, app_client):
        from main import app
        ws_id = _ws_id()
        ctx = _make_ctx(permissions=["documents:delete"], workspace_id=ws_id)
        self._inject_ctx_and_workspace(app, ctx, ws_id)

        with patch(
            "src.api.endpoints.documents.DocumentRepository.soft_delete",
            new_callable=AsyncMock, return_value=False,
        ):
            resp = app_client.delete(
                f"/api/v1/workspaces/{ws_id}/documents/{_user_id()}",
                headers={"Authorization": "Bearer fake"},
            )
        app.dependency_overrides.clear()
        assert resp.status_code == 404

    def test_upload_requires_documents_create_permission(self, app_client):
        from main import app
        ws_id = _ws_id()
        ctx = _make_ctx(permissions=[], workspace_id=ws_id)  # no documents:create
        self._inject_ctx_and_workspace(app, ctx, ws_id)

        import io
        resp = app_client.post(
            f"/api/v1/workspaces/{ws_id}/documents",
            files={"file": ("test.txt", io.BytesIO(b"hello"), "text/plain")},
            headers={"Authorization": "Bearer fake"},
        )
        app.dependency_overrides.clear()
        assert resp.status_code == 403

    def test_upload_unsupported_file_type_returns_415(self, app_client):
        from main import app
        ws_id = _ws_id()
        ctx = _make_ctx(permissions=["documents:create"], workspace_id=ws_id)
        self._inject_ctx_and_workspace(app, ctx, ws_id)

        import io
        resp = app_client.post(
            f"/api/v1/workspaces/{ws_id}/documents",
            files={"file": ("test.exe", io.BytesIO(b"evil"), "application/octet-stream")},
            headers={"Authorization": "Bearer fake"},
        )
        app.dependency_overrides.clear()
        # 415 or 422 are both acceptable for unsupported type
        assert resp.status_code in (415, 422)
