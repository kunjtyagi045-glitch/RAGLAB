"""
Security tests for authentication and authorization.

These tests verify the mandatory security properties from the master spec.
All tests run without real DB/Redis — services are mocked.
"""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.core.exceptions import (
    AuthenticationError,
    PermissionDeniedError,
    TokenExpiredError,
    TokenInvalidError,
    WorkspaceMembershipError,
)
from src.core.schemas import UserContext


# ── Password hashing ──────────────────────────────────────────────────────────

class TestPasswordSecurity:
    def test_hash_is_not_plaintext(self):
        from src.auth.password_handler import hash_password
        h = hash_password("MySecret1")
        assert h != "MySecret1"
        assert h.startswith("$argon2id$")

    def test_correct_password_verifies(self):
        from src.auth.password_handler import hash_password, verify_password
        h = hash_password("MySecret1")
        assert verify_password("MySecret1", h) is True

    def test_wrong_password_raises(self):
        from src.auth.password_handler import hash_password, verify_password
        h = hash_password("MySecret1")
        with pytest.raises(AuthenticationError):
            verify_password("WrongPass1", h)

    def test_different_hashes_for_same_password(self):
        """Argon2id uses random salts — two hashes of the same password differ."""
        from src.auth.password_handler import hash_password
        h1 = hash_password("MySecret1")
        h2 = hash_password("MySecret1")
        assert h1 != h2

    def test_needs_rehash_false_for_current_params(self):
        from src.auth.password_handler import hash_password, needs_rehash
        h = hash_password("MySecret1")
        assert needs_rehash(h) is False


# ── JWT tokens ────────────────────────────────────────────────────────────────

class TestJWTSecurity:
    def test_access_token_round_trip(self):
        from src.auth.jwt_handler import create_access_token, decode_access_token
        uid = str(uuid.uuid4())
        wid = str(uuid.uuid4())
        token = create_access_token(uid, wid, ["employee"], ["chat:query"])
        payload = decode_access_token(token)
        assert payload["sub"] == uid
        assert payload["wid"] == wid
        assert "employee" in payload["roles"]

    def test_tampered_token_raises(self):
        from src.auth.jwt_handler import create_access_token, decode_access_token
        token = create_access_token(str(uuid.uuid4()), str(uuid.uuid4()), [], [])
        tampered = token[:-4] + "XXXX"
        with pytest.raises(TokenInvalidError):
            decode_access_token(tampered)

    def test_expired_token_raises(self):
        import jwt as pyjwt
        from src.core.config import get_settings
        from src.auth.jwt_handler import decode_access_token, _ALG
        from datetime import datetime, timezone, timedelta

        s = get_settings()
        payload = {
            "sub": str(uuid.uuid4()),
            "wid": str(uuid.uuid4()),
            "roles": [], "perms": [], "type": "access",
            "iss": s.jwt_issuer, "aud": s.jwt_audience,
            "exp": datetime.now(tz=timezone.utc) - timedelta(seconds=1),
            "iat": datetime.now(tz=timezone.utc) - timedelta(minutes=20),
            "jti": str(uuid.uuid4()),
        }
        expired_token = pyjwt.encode(payload, s.jwt_secret_key, algorithm=_ALG)
        with pytest.raises(TokenExpiredError):
            decode_access_token(expired_token)

    def test_refresh_token_used_as_access_token_rejected(self):
        import jwt as pyjwt
        from src.core.config import get_settings
        from src.auth.jwt_handler import decode_access_token, _ALG
        from datetime import datetime, timezone, timedelta

        s = get_settings()
        payload = {
            "sub": str(uuid.uuid4()), "wid": str(uuid.uuid4()),
            "roles": [], "perms": [], "type": "refresh",  # wrong type
            "iss": s.jwt_issuer, "aud": s.jwt_audience,
            "exp": datetime.now(tz=timezone.utc) + timedelta(minutes=15),
            "iat": datetime.now(tz=timezone.utc),
            "jti": str(uuid.uuid4()),
        }
        token = pyjwt.encode(payload, s.jwt_secret_key, algorithm=_ALG)
        with pytest.raises(TokenInvalidError, match="type must be 'access'"):
            decode_access_token(token)

    def test_wrong_secret_raises(self):
        import jwt as pyjwt
        from src.auth.jwt_handler import decode_access_token, _ALG
        from src.core.config import get_settings
        from datetime import datetime, timezone, timedelta

        s = get_settings()
        payload = {
            "sub": str(uuid.uuid4()), "wid": str(uuid.uuid4()),
            "roles": [], "perms": [], "type": "access",
            "iss": s.jwt_issuer, "aud": s.jwt_audience,
            "exp": datetime.now(tz=timezone.utc) + timedelta(minutes=15),
            "iat": datetime.now(tz=timezone.utc),
            "jti": str(uuid.uuid4()),
        }
        token = pyjwt.encode(payload, "wrong-secret", algorithm=_ALG)
        with pytest.raises(TokenInvalidError):
            decode_access_token(token)


# ── Permission checks ─────────────────────────────────────────────────────────

class TestPermissionChecker:
    def _ctx(self, permissions: set[str]) -> UserContext:
        return UserContext(
            user_id=uuid.uuid4(),
            workspace_id=uuid.uuid4(),
            roles=["employee"],
            permissions=permissions,
            permission_version=1,
        )

    def test_required_permission_present_passes(self):
        from src.authorization.permission_checker import require_permission
        ctx = self._ctx({"documents:read", "chat:query"})
        require_permission(ctx, "chat:query")

    def test_missing_permission_raises(self):
        from src.authorization.permission_checker import require_permission
        ctx = self._ctx({"chat:query"})
        with pytest.raises(PermissionDeniedError):
            require_permission(ctx, "documents:delete")

    def test_empty_permissions_raises(self):
        from src.authorization.permission_checker import require_permission
        ctx = self._ctx(set())
        with pytest.raises(PermissionDeniedError):
            require_permission(ctx, "chat:query")


# ── RBAC role assignment security ─────────────────────────────────────────────

class TestRoleAssignmentSecurity:
    @pytest.mark.asyncio
    async def test_user_cannot_assign_self_admin(self):
        """Security test: users cannot assign themselves the admin role."""
        from src.users.role_service import assign_role

        user_id = str(uuid.uuid4())
        role_id = str(uuid.uuid4())
        workspace_id = str(uuid.uuid4())

        mock_db = AsyncMock()
        mock_role = MagicMock()
        mock_role.name = "admin"
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = mock_role
        mock_db.execute = AsyncMock(return_value=mock_result)

        with pytest.raises(PermissionDeniedError, match="cannot assign"):
            await assign_role(
                user_id=user_id,
                role_id=role_id,
                workspace_id=workspace_id,
                assigned_by=user_id,
                db=mock_db,
            )

    @pytest.mark.asyncio
    async def test_different_assignor_can_assign_admin(self):
        from src.users.role_service import assign_role

        user_id = str(uuid.uuid4())
        admin_id = str(uuid.uuid4())
        role_id = str(uuid.uuid4())
        workspace_id = str(uuid.uuid4())

        mock_db = AsyncMock()
        mock_role = MagicMock()
        mock_role.id = role_id
        mock_role.name = "admin"

        mock_role_result = MagicMock()
        mock_role_result.scalar_one_or_none.return_value = mock_role
        mock_existing_result = MagicMock()
        mock_existing_result.scalar_one_or_none.return_value = None

        mock_db.execute = AsyncMock(side_effect=[mock_role_result, mock_existing_result])
        mock_db.add = MagicMock()
        mock_db.flush = AsyncMock()

        result = await assign_role(
            user_id=user_id,
            role_id=role_id,
            workspace_id=workspace_id,
            assigned_by=admin_id,
            db=mock_db,
        )
        assert result is not None


# ── Workspace isolation ────────────────────────────────────────────────────────

class TestWorkspaceIsolation:
    @pytest.mark.asyncio
    async def test_non_member_raises_workspace_error(self):
        from src.authorization.permission_checker import require_workspace_member

        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = None
        mock_db.execute = AsyncMock(return_value=mock_result)

        with pytest.raises(WorkspaceMembershipError):
            await require_workspace_member(
                user_id=str(uuid.uuid4()),
                workspace_id=str(uuid.uuid4()),
                db=mock_db,
            )

    @pytest.mark.asyncio
    async def test_member_passes(self):
        from src.authorization.permission_checker import require_workspace_member

        mock_db = AsyncMock()
        mock_result = MagicMock()
        mock_result.scalar_one_or_none.return_value = MagicMock()
        mock_db.execute = AsyncMock(return_value=mock_result)

        await require_workspace_member(
            user_id=str(uuid.uuid4()),
            workspace_id=str(uuid.uuid4()),
            db=mock_db,
        )


# ── Endpoint security (unauthenticated → 401) ─────────────────────────────────

class TestUserEndpointSecurity:
    def test_unauthenticated_request_to_me_returns_401(self, app_client):
        response = app_client.get("/api/v1/auth/me")
        assert response.status_code == 401

    def test_unauthenticated_request_to_users_returns_401(self, app_client):
        response = app_client.get("/api/v1/users")
        assert response.status_code == 401

    def test_unauthenticated_request_to_workspaces_returns_401(self, app_client):
        response = app_client.get("/api/v1/workspaces")
        assert response.status_code == 401

    def test_invalid_token_returns_401(self, app_client):
        response = app_client.get(
            "/api/v1/auth/me",
            headers={"Authorization": "Bearer not.a.real.token"},
        )
        assert response.status_code == 401

    def test_assign_role_to_self_via_api_blocked(self, app_client):
        """
        Even if someone crafts a valid token, assigning roles to yourself
        must be rejected at the service layer (tested in TestRoleAssignmentSecurity).
        Here we verify the endpoint is protected by auth at minimum.
        """
        response = app_client.post(
            "/api/v1/users/some-user-id/roles",
            json={"role_id": "some-role", "workspace_id": "some-ws"},
        )
        assert response.status_code == 401
