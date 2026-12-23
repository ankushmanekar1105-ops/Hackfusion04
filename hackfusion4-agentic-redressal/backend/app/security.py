import hashlib
import hmac
import logging
import os
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict

import bcrypt
import jwt
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load .env from project root or backend dir before reading security config
BASE_DIR = Path(__file__).resolve().parents[2]
load_dotenv(BASE_DIR / ".env")
load_dotenv()

_env_jwt_secret = os.getenv("JWT_SECRET_KEY", "").strip()
if not _env_jwt_secret:
    # Ephemeral fallback for local dev only; always configure JWT_SECRET_KEY in production.
    _env_jwt_secret = secrets.token_urlsafe(48)
    logger.warning(
        "JWT_SECRET_KEY is not set; using an ephemeral process secret. "
        "Set JWT_SECRET_KEY in the environment for persistent tokens across restarts."
    )

JWT_SECRET_KEY: str = _env_jwt_secret
JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256").strip() or "HS256"
JWT_EXPIRE_MINUTES: int = int(os.getenv("JWT_EXPIRE_MINUTES", "1440"))
AUTH_PEPPER: str = os.getenv("AUTH_PEPPER", "")
BCRYPT_ROUNDS: int = max(4, min(16, int(os.getenv("BCRYPT_ROUNDS", "12"))))


def generate_salt() -> str:
    """Generate a cryptographically secure 128-bit (32 hex char) per-user salt."""
    return secrets.token_hex(16)


def _salted_prehash(plain_secret: str, salt: str) -> bytes:
    """
    Combine the user's explicit random salt (and optional server-side AUTH_PEPPER)
    with the plaintext secret via HMAC-SHA256 before passing to bcrypt.

    This guarantees:
    - An explicit, database-stored per-user salt is always mixed into the digest.
    - Fixed 64-byte ASCII output safely avoids bcrypt's 72-byte input truncation limit.
    """
    if not salt:
        raise ValueError("A non-empty per-user salt is required for hashing.")
    key = f"{AUTH_PEPPER}:{salt}".encode("utf-8")
    digest = hmac.new(key, plain_secret.encode("utf-8"), hashlib.sha256).hexdigest()
    return digest.encode("ascii")


def hash_secret(plain_secret: str, salt: str) -> str:
    """Hash a password or PIN using explicit per-user salt + adaptive bcrypt."""
    prehashed = _salted_prehash(plain_secret, salt)
    bcrypt_salt = bcrypt.gensalt(rounds=BCRYPT_ROUNDS)
    hashed = bcrypt.hashpw(prehashed, bcrypt_salt)
    return hashed.decode("utf-8")


def verify_secret(plain_secret: str, salt: str, stored_hash: str) -> bool:
    """Verify a password or PIN in constant time against its stored salt and bcrypt hash."""
    if not plain_secret or not salt or not stored_hash:
        return False
    try:
        prehashed = _salted_prehash(plain_secret, salt)
        return bcrypt.checkpw(prehashed, stored_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def create_access_token(
    user_id: int,
    role: str,
    identifier: str,
    name: str,
    taluka: str,
    expires_minutes: int | None = None,
) -> str:
    """Create a signed stateless JWT access token."""
    now = datetime.now(timezone.utc)
    ttl = expires_minutes if expires_minutes is not None else JWT_EXPIRE_MINUTES
    payload: Dict[str, Any] = {
        "sub": str(user_id),
        "role": role.upper(),
        "identifier": identifier,
        "name": name,
        "taluka": taluka,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(minutes=ttl)).timestamp()),
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> Dict[str, Any]:
    """Decode and validate a signed JWT access token; raises ValueError on failure."""
    try:
        payload = jwt.decode(
            token,
            JWT_SECRET_KEY,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["sub", "role", "identifier", "exp"]},
        )
        return payload
    except jwt.ExpiredSignatureError as exc:
        raise ValueError("Token has expired. Please sign in again.") from exc
    except jwt.InvalidTokenError as exc:
        raise ValueError("Invalid authentication token.") from exc
