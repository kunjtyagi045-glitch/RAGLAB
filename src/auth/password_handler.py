"""
Password hashing and verification using Argon2id.

Why Argon2id?
- Winner of the Password Hashing Competition (2015).
- Resistant to GPU brute-force (memory-hard) and side-channel attacks.
- 'id' variant combines the data-independent and data-dependent memory access
  patterns of Argon2i and Argon2d, giving the best security profile.

We use argon2-cffi which wraps the reference C implementation.

Time complexity: O(time_cost * memory_cost) per hash — deliberately slow.
Space complexity: O(memory_cost) per hash operation.
"""

from __future__ import annotations

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from src.core.exceptions import AuthenticationError

# OWASP-recommended Argon2id parameters (as of 2024):
# - memory_cost: 64 MiB
# - time_cost:   3 iterations
# - parallelism: 4 threads
# These values make each hash take ~100-300ms on a modern CPU — acceptable
# for login but prohibitive for large-scale offline attacks.
_hasher = PasswordHasher(
    time_cost=3,
    memory_cost=65536,   # 64 MiB in KiB
    parallelism=4,
    hash_len=32,
    salt_len=16,
)


def hash_password(plaintext: str) -> str:
    """
    Hash a plaintext password. Returns the full Argon2id encoded string
    which includes algorithm parameters, salt, and hash — safe to store directly.
    Never store the plaintext.
    """
    return _hasher.hash(plaintext)


def verify_password(plaintext: str, hashed: str) -> bool:
    """
    Verify a plaintext password against a stored Argon2id hash.
    Returns True on match.
    Raises AuthenticationError on mismatch or invalid hash format.

    argon2-cffi also handles automatic rehashing detection via needs_rehash().
    """
    try:
        return _hasher.verify(hashed, plaintext)
    except VerifyMismatchError:
        raise AuthenticationError("Invalid credentials.")
    except (VerificationError, InvalidHashError):
        raise AuthenticationError("Invalid credentials.")


def needs_rehash(hashed: str) -> bool:
    """
    Returns True if the stored hash was created with weaker parameters
    than the current _hasher configuration.
    Call this after a successful login — if True, rehash and update the DB.
    """
    return _hasher.check_needs_rehash(hashed)
