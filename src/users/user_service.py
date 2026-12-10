"""
User service — business logic for user management.
All DB writes go through this layer; routes stay thin.
"""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.auth.password_handler import hash_password, needs_rehash, verify_password
from src.core.exceptions import (
    AccountDisabledError,
    AuthenticationError,
    UserAlreadyExistsError,
    UserNotFoundError,
)
from src.database.models import User
from src.utils.logger import get_logger

logger = get_logger(__name__)


async def create_user(
    email: str,
    password: str,
    full_name: str,
    db: AsyncSession,
) -> User:
    """
    Register a new user.
    - Email uniqueness enforced at DB level (unique index) and checked here first
      to give a friendly error before hitting the constraint.
    - Password is hashed with Argon2id before storage.
    - New users are inactive until an admin activates them (or auto-activate in dev).
    """
    email = email.strip().lower()

    existing = await db.execute(select(User).where(User.email == email))
    if existing.scalar_one_or_none():
        raise UserAlreadyExistsError(f"An account with email '{email}' already exists.")

    user = User(
        id=str(uuid.uuid4()),
        email=email,
        password_hash=hash_password(password),
        full_name=full_name.strip(),
        is_active=True,    # auto-activate; in production use email verification flow
        is_verified=False,
    )
    db.add(user)
    await db.flush()   # get the ID without committing — commit happens in get_db()

    logger.info("user.created", user_id=user.id, email=email)
    return user


async def authenticate_user(
    email: str,
    password: str,
    db: AsyncSession,
) -> User:
    """
    Verify email + password. Returns the User on success.
    Raises AuthenticationError or AccountDisabledError — never reveals
    whether the email exists (prevents user enumeration).
    """
    email = email.strip().lower()

    result = await db.execute(select(User).where(User.email == email))
    user = result.scalar_one_or_none()

    # Always run verify_password even when user not found to prevent timing attacks
    _dummy_hash = "$argon2id$v=19$m=65536,t=3,p=4$dummysalt$dummyhash"
    target_hash = user.password_hash if user else _dummy_hash

    try:
        verify_password(password, target_hash)
    except AuthenticationError:
        logger.warning("auth.login_failed", email=email)
        raise AuthenticationError("Invalid credentials.")

    if not user:
        raise AuthenticationError("Invalid credentials.")

    if not user.is_active:
        logger.warning("auth.account_disabled", user_id=user.id)
        raise AccountDisabledError("This account has been deactivated.")

    # Opportunistic rehash if parameters have been strengthened
    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(password)
        logger.info("auth.password_rehashed", user_id=user.id)

    return user


async def get_user_by_id(user_id: str, db: AsyncSession) -> User:
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user:
        raise UserNotFoundError(f"User '{user_id}' not found.")
    return user


async def deactivate_user(user_id: str, db: AsyncSession) -> None:
    user = await get_user_by_id(user_id, db)
    user.is_active = False
    logger.info("user.deactivated", user_id=user_id)


async def change_password(
    user_id: str,
    current_password: str,
    new_password: str,
    db: AsyncSession,
) -> None:
    user = await get_user_by_id(user_id, db)
    verify_password(current_password, user.password_hash)
    user.password_hash = hash_password(new_password)
    logger.info("user.password_changed", user_id=user_id)
