"""Password hashing and login tokens.

Passwords are hashed with bcrypt. Login tokens are signed JWTs that expire after TOKEN_MINUTES,
using SECRET_KEY from .env.
"""

import hashlib
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import bcrypt
import jwt
import psycopg
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from api.db import get_conn

load_dotenv(override=True)

ALGORITHM = "HS256"
_bearer_scheme = HTTPBearer(auto_error=False)


def _get_secret_key() -> str:
    secret = os.environ.get("SECRET_KEY", "").strip()
    if not secret:
        raise RuntimeError("SECRET_KEY is not configured in .env")
    return secret


def _get_token_minutes() -> int:
    return int(os.environ.get("TOKEN_MINUTES", "60"))


def _prepare_password_bytes(plain: str) -> bytes:
    """Encode password to UTF-8; pre-hash with SHA-256 if UTF-8 bytes exceed bcrypt's 72-byte limit."""
    raw = plain.encode("utf-8")
    if len(raw) > 72:
        return hashlib.sha256(raw).hexdigest().encode("utf-8")
    return raw


def hash_password(plain: str) -> str:
    """Hash a plain-text password with salted bcrypt."""
    salt = bcrypt.gensalt()
    return bcrypt.hashpw(_prepare_password_bytes(plain), salt).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    """Verify a plain-text password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(_prepare_password_bytes(plain), hashed.encode("utf-8"))
    except Exception:
        return False


def create_token(user_id: int) -> str:
    """Create a signed JWT expiring after TOKEN_MINUTES (default 60)."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(minutes=_get_token_minutes()),
    }
    return jwt.encode(payload, _get_secret_key(), algorithm=ALGORITHM)


def read_token(token: str) -> int:
    """Validate and decode a JWT, returning the integer user_id or raising 401."""
    try:
        payload = jwt.decode(token, _get_secret_key(), algorithms=[ALGORITHM])
        return int(payload["sub"])
    except (jwt.PyJWTError, KeyError, ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    conn: psycopg.Connection = Depends(get_conn),
) -> Dict[str, Any]:
    """FastAPI dependency that verifies Bearer token and returns the logged-in user."""
    if (
        credentials is None
        or credentials.scheme.lower() != "bearer"
        or not credentials.credentials
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = read_token(credentials.credentials)
    row = conn.execute(
        "SELECT user_id, user_email, user_name FROM user_table WHERE user_id = %s",
        (user_id,),
    ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return {"user_id": row[0], "email": row[1], "name": row[2]}
