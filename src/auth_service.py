"""Local username/password authentication for PaperMate."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import sqlite3
from typing import Any

from config import settings
from src.db import get_db_connection, init_db, transaction

PBKDF2_ALGORITHM = "pbkdf2_sha256"
PBKDF2_ITERATIONS = 260_000
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_.\-\u4e00-\u9fff]{3,32}$")
PASSWORD_MIN_LENGTH = settings.password_min_length


def normalize_username(username: str) -> str:
    """Return the canonical username used for login and display."""
    return re.sub(r"\s+", "", username or "").strip()


def validate_credentials(username: str, password: str) -> tuple[str, str]:
    """Validate registration/login input and return normalized values."""
    clean_username = normalize_username(username)
    clean_password = password or ""
    if not USERNAME_PATTERN.fullmatch(clean_username):
        raise ValueError("用户名需要 3-32 位，可包含中英文、数字、点、短横线和下划线。")
    if len(clean_password) > 1024:
        raise ValueError("密码过长。")
    if not clean_password.strip() or len(clean_password) < PASSWORD_MIN_LENGTH:
        raise ValueError(f"密码至少需要 {PASSWORD_MIN_LENGTH} 位。")
    return clean_username, clean_password


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256."""
    password_salt = salt or os.urandom(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        password_salt,
        PBKDF2_ITERATIONS,
    )
    return "$".join(
        [
            PBKDF2_ALGORITHM,
            str(PBKDF2_ITERATIONS),
            password_salt.hex(),
            digest.hex(),
        ]
    )


def verify_password(password: str, stored_hash: str) -> bool:
    """Return whether a plain password matches the stored PBKDF2 hash."""
    try:
        algorithm, iterations_text, salt_hex, digest_hex = stored_hash.split("$", 3)
        iterations = int(iterations_text)
        salt = bytes.fromhex(salt_hex)
        expected_digest = bytes.fromhex(digest_hex)
    except (ValueError, TypeError, AttributeError):
        return False

    if algorithm != PBKDF2_ALGORITHM or not 1 <= iterations <= 5_000_000:
        return False

    actual_digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(actual_digest, expected_digest)


def create_user(username: str, password: str, *, registration_code: str = "") -> dict[str, Any]:
    """Create a new local user account."""
    if not settings.allow_registration:
        raise PermissionError("此工作区已关闭注册，请联系管理员。")
    if settings.registration_code and not hmac.compare_digest(
        settings.registration_code.encode(), registration_code.strip().encode()
    ):
        raise ValueError("注册码不正确，请向管理员确认。")
    return provision_local_user(username, password)


def provision_local_user(username: str, password: str) -> dict[str, Any]:
    """For local operators and the registration gate. Never expose directly as a UI action."""
    clean_username, clean_password = validate_credentials(username, password)
    encoded = hash_password(clean_password)
    try:
        with transaction() as connection:
            # Legacy databases may have a case-sensitive UNIQUE constraint.
            if connection.execute(
                "SELECT 1 FROM users WHERE username = ? COLLATE NOCASE", (clean_username,)
            ).fetchone():
                raise ValueError("该用户名已被使用，请登录或换一个用户名。")
            cursor = connection.execute(
                """
                INSERT INTO users (username, password_hash)
                VALUES (?, ?)
                """,
                (clean_username, encoded),
            )
            user_id = int(cursor.lastrowid)
    except sqlite3.IntegrityError as exc:
        raise ValueError("该用户名已被使用，请登录或换一个用户名。") from exc

    return {"user_id": user_id, "username": clean_username, "session_version": 1}


def authenticate_user(username: str, password: str) -> dict[str, Any] | None:
    """Authenticate a local user and update the last-login timestamp."""
    clean_username = normalize_username(username)
    if not clean_username or not password or len(password) > 1024:
        return None

    init_db()
    with get_db_connection() as connection:
        row = connection.execute(
            """
            SELECT user_id, username, password_hash, session_version,
                locked_until > CURRENT_TIMESTAMP AS locked
            FROM users
            WHERE username = ? COLLATE NOCASE
            """,
            (clean_username,),
        ).fetchone()
        if not row or row["locked"]:
            return None
        if not verify_password(password, str(row["password_hash"])):
            connection.execute(
                """UPDATE users SET
                    locked_until = CASE WHEN login_failures >= 4 THEN datetime('now', '+1 minute') END,
                    login_failures = (login_failures + 1) % 5 WHERE user_id = ? AND password_hash = ?
                    AND (locked_until IS NULL OR locked_until <= CURRENT_TIMESTAMP)""",
                (row["user_id"], row["password_hash"]),
            )
            return None
        cursor = connection.execute(
            """UPDATE users SET last_login_at = CURRENT_TIMESTAMP, login_failures = 0, locked_until = NULL
               WHERE user_id = ? AND password_hash = ? AND session_version = ?
               AND (locked_until IS NULL OR locked_until <= CURRENT_TIMESTAMP)""",
            (row["user_id"], row["password_hash"], row["session_version"]),
        )
        if not cursor.rowcount:
            return None
    return {
        "user_id": int(row["user_id"]),
        "username": str(row["username"]),
        "session_version": row["session_version"],
    }


def change_password(user_id: int, current: str, new: str) -> None:
    """Update credentials and revoke all previous sessions."""
    init_db()
    with get_db_connection() as conn:
        row = conn.execute(
            "SELECT username, password_hash FROM users WHERE user_id = ?", (user_id,)
        ).fetchone()
        if not row or not verify_password(current, row["password_hash"]):
            raise ValueError("当前密码不正确。")
        validate_credentials(row["username"], new)
        if current == new:
            raise ValueError("新密码需要与当前密码不同。")
        cursor = conn.execute(
            """UPDATE users SET password_hash = ?, session_version = session_version + 1,
               locked_until = NULL, login_failures = 0 WHERE user_id = ? AND password_hash = ?""",
            (hash_password(new), user_id, row["password_hash"]),
        )
        if not cursor.rowcount:
            raise ValueError("账户状态已变化，请重新登录。")


def revoke_sessions(user_id: int, *, session_version: int) -> None:
    """Invalidate the active session and its peers without changing the password."""
    with transaction() as conn:
        result = conn.execute(
            """UPDATE users SET session_version=session_version+1
               WHERE user_id=? AND session_version=?""",
            (user_id, session_version),
        )
        if not result.rowcount:
            raise PermissionError("登录状态已变化，请重新登录。")


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    """Return a user record by id."""
    init_db()
    with get_db_connection() as connection:
        row = connection.execute(
            """
            SELECT user_id, username, created_at, last_login_at, session_version
            FROM users
            WHERE user_id = ?
            """,
            (int(user_id),),
        ).fetchone()

    return dict(row) if row else None
