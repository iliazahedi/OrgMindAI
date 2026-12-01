"""Users, roles and per-organization access.

Login is optional so the local single-user setup keeps working: set
``ORGMIND_REQUIRE_LOGIN=1`` to turn it on. Passwords are stored as salted
PBKDF2-SHA256 hashes; five wrong passwords lock the account for five minutes.

Roles per organization:  viewer (ask questions) < editor (upload / edit documents)
< admin (delete documents, manage the organization). A user with ``is_admin`` is
an administrator of every organization and can manage users.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .database import database_connection, initialize_database

ROLE_RANK = {"viewer": 1, "editor": 2, "admin": 3}
MAX_FAILED_ATTEMPTS = 5
LOCK_MINUTES = 5
MIN_PASSWORD_LENGTH = 8
_USERNAME = re.compile(r"^[\w.@\-]{3,64}$")


class AuthError(ValueError):
    """Invalid credentials, locked account, or invalid user data."""


def is_login_required() -> bool:
    return os.getenv("ORGMIND_REQUIRE_LOGIN", "").strip().lower() in {"1", "true", "yes", "on"}


def _iterations() -> int:
    try:
        return max(1000, int(os.getenv("ORGMIND_PBKDF2_ITERATIONS", "310000")))
    except ValueError:
        return 310000


def hash_password(password: str, iterations: int | None = None) -> str:
    iterations = iterations or _iterations()
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt_hex, digest_hex = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest.hex(), digest_hex)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _check_new_credentials(username: str, password: str) -> str:
    username = (username or "").strip()
    if not _USERNAME.match(username):
        raise AuthError("نام کاربری باید ۳ تا ۶۴ نویسه (حرف، عدد، نقطه، خط تیره یا @) باشد.")
    if len(password or "") < MIN_PASSWORD_LENGTH:
        raise AuthError(f"رمز عبور باید حداقل {MIN_PASSWORD_LENGTH} نویسه باشد.")
    return username


def create_user(
    username: str, password: str, *, is_admin: bool = False,
    db_path: str | Path | None = None,
) -> str:
    username = _check_new_credentials(username, password)
    initialize_database(db_path)
    user_id = str(uuid.uuid4())
    with database_connection(db_path) as connection:
        exists = connection.execute(
            "SELECT 1 FROM users WHERE username = ?", (username,)
        ).fetchone()
        if exists:
            raise AuthError("این نام کاربری قبلاً ثبت شده است.")
        connection.execute(
            "INSERT INTO users(id, username, password_hash, is_admin, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, username, hash_password(password), 1 if is_admin else 0,
             _now().isoformat(timespec="seconds")),
        )
    return user_id


def has_any_user(db_path: str | Path | None = None) -> bool:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        return connection.execute("SELECT 1 FROM users LIMIT 1").fetchone() is not None


def authenticate(
    username: str, password: str, db_path: str | Path | None = None
) -> dict[str, Any]:
    """Return the user dict, or raise AuthError (wrong password / locked / disabled)."""
    initialize_database(db_path)
    username = (username or "").strip()
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()
        if row is None:
            hash_password(password or "")  # keep timing similar for unknown names
            raise AuthError("نام کاربری یا رمز عبور درست نیست.")
        if row["locked_until"] and datetime.fromisoformat(row["locked_until"]) > _now():
            raise AuthError("حساب به‌دلیل تلاش‌های ناموفق موقتاً قفل است؛ چند دقیقه بعد دوباره امتحان کن.")
        if not verify_password(password or "", row["password_hash"]):
            attempts = row["failed_attempts"] + 1
            locked_until = None
            if attempts >= MAX_FAILED_ATTEMPTS:
                locked_until = (_now() + timedelta(minutes=LOCK_MINUTES)).isoformat(timespec="seconds")
                attempts = 0
            connection.execute(
                "UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
                (attempts, locked_until, row["id"]),
            )
            connection.commit()  # keep the counter even though we raise
            raise AuthError("نام کاربری یا رمز عبور درست نیست.")
        if not row["is_active"]:
            raise AuthError("این حساب غیرفعال شده است.")
        connection.execute(
            "UPDATE users SET failed_attempts = 0, locked_until = NULL WHERE id = ?",
            (row["id"],),
        )
    return {"id": row["id"], "username": row["username"], "is_admin": bool(row["is_admin"])}


def set_password(user_id: str, new_password: str, db_path: str | Path | None = None) -> None:
    if len(new_password or "") < MIN_PASSWORD_LENGTH:
        raise AuthError(f"رمز عبور باید حداقل {MIN_PASSWORD_LENGTH} نویسه باشد.")
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        cursor = connection.execute(
            "UPDATE users SET password_hash = ?, failed_attempts = 0, locked_until = NULL WHERE id = ?",
            (hash_password(new_password), user_id),
        )
        if cursor.rowcount == 0:
            raise AuthError("کاربر پیدا نشد.")


def _other_active_admins(connection, user_id: str) -> int:
    return connection.execute(
        "SELECT COUNT(*) AS n FROM users WHERE is_admin = 1 AND is_active = 1 AND id != ?", (user_id,)
    ).fetchone()["n"]


def _is_active_admin(connection, user_id: str) -> bool:
    row = connection.execute("SELECT is_admin, is_active FROM users WHERE id = ?", (user_id,)).fetchone()
    return bool(row and row["is_admin"] and row["is_active"])


def set_user_active(user_id: str, active: bool, db_path: str | Path | None = None) -> None:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        if not active and _is_active_admin(connection, user_id) and not _other_active_admins(connection, user_id):
            raise AuthError("آخرین مدیر فعال را نمی‌شود غیرفعال کرد؛ وگرنه کسی نمی‌تواند وارد شود.")
        connection.execute("UPDATE users SET is_active = ? WHERE id = ?", (1 if active else 0, user_id))


def set_user_admin(user_id: str, is_admin: bool, db_path: str | Path | None = None) -> None:
    """Make a user a global administrator or take that away (never from the last active admin)."""
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        if not is_admin and _is_active_admin(connection, user_id) and not _other_active_admins(connection, user_id):
            raise AuthError("آخرین مدیر فعال را نمی‌شود از مدیریت برداشت.")
        cursor = connection.execute("UPDATE users SET is_admin = ? WHERE id = ?", (1 if is_admin else 0, user_id))
        if cursor.rowcount == 0:
            raise AuthError("کاربر پیدا نشد.")


def delete_user(user_id: str, db_path: str | Path | None = None) -> str:
    """Delete a user with their memberships, tokens, limits and Telegram link; returns the username.

    Questions already logged stay (they only carry the user name). The last active
    administrator cannot be deleted.
    """
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute("SELECT username FROM users WHERE id = ?", (user_id,)).fetchone()
        if row is None:
            raise AuthError("کاربر پیدا نشد.")
        if _is_active_admin(connection, user_id) and not _other_active_admins(connection, user_id):
            raise AuthError("آخرین مدیر فعال را نمی‌شود حذف کرد.")
        connection.execute("DELETE FROM users WHERE id = ?", (user_id,))
    return row["username"]


def get_user(user_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT id, username, is_admin, is_active, created_at FROM users WHERE id = ?", (user_id,)
        ).fetchone()
    return dict(row) if row else None


def find_user(username: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT id, username, is_admin, is_active, created_at FROM users WHERE username = ?",
            ((username or "").strip(),),
        ).fetchone()
    return dict(row) if row else None


def generate_password(length: int = 12) -> str:
    """A readable random password (no look-alike characters such as 0/O or 1/l)."""
    alphabet = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789"
    return "".join(secrets.choice(alphabet) for _ in range(max(MIN_PASSWORD_LENGTH, length)))


def change_password(
    user_id: str, old_password: str, new_password: str, db_path: str | Path | None = None
) -> None:
    """A user changes their own password (the old one must be right)."""
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute("SELECT password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
    if row is None:
        raise AuthError("کاربر پیدا نشد.")
    if not verify_password(old_password or "", row["password_hash"]):
        raise AuthError("رمز فعلی درست نیست.")
    set_password(user_id, new_password, db_path)


def list_users(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT id, username, is_admin, is_active, created_at FROM users ORDER BY username"
        ).fetchall()
    return [dict(row) for row in rows]


def grant_access(
    user_id: str, organization_id: str, role: str, db_path: str | Path | None = None
) -> None:
    if role not in ROLE_RANK:
        raise AuthError(f"نقش نامعتبر است: {role}")
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        connection.execute(
            "INSERT INTO memberships(user_id, organization_id, role) VALUES (?, ?, ?) "
            "ON CONFLICT(user_id, organization_id) DO UPDATE SET role = excluded.role",
            (user_id, organization_id, role),
        )


def revoke_access(user_id: str, organization_id: str, db_path: str | Path | None = None) -> None:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        connection.execute(
            "DELETE FROM memberships WHERE user_id = ? AND organization_id = ?",
            (user_id, organization_id),
        )


def list_user_organizations(
    user: dict[str, Any], db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """Organizations this user may open, each with the user's role."""
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        if user.get("is_admin"):
            rows = connection.execute(
                "SELECT id, name, 'admin' AS role FROM organizations ORDER BY name COLLATE NOCASE"
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT o.id, o.name, m.role FROM memberships m "
                "JOIN organizations o ON o.id = m.organization_id "
                "WHERE m.user_id = ? ORDER BY o.name COLLATE NOCASE",
                (user["id"],),
            ).fetchall()
    return [dict(row) for row in rows]


def role_for(
    user: dict[str, Any], organization_id: str, db_path: str | Path | None = None
) -> str | None:
    if user.get("is_admin"):
        return "admin"
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT role FROM memberships WHERE user_id = ? AND organization_id = ?",
            (user["id"], organization_id),
        ).fetchone()
    return row["role"] if row else None


def has_role(
    user: dict[str, Any], organization_id: str, minimum: str,
    db_path: str | Path | None = None,
) -> bool:
    role = role_for(user, organization_id, db_path)
    return role is not None and ROLE_RANK[role] >= ROLE_RANK[minimum]


# ==================================================
# API tokens (for orgmind/api.py)
# ==================================================

TOKEN_PREFIX = "omk_"


def _token_hash(token: str) -> str:
    # Tokens are long random strings, so a plain SHA-256 is enough (no salt/stretching needed).
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_api_token(user_id: str, name: str, db_path: str | Path | None = None) -> str:
    """Create a token for a user. The token is shown ONCE; only its hash is stored."""
    name = (name or "").strip()
    if not name:
        raise AuthError("برای توکن یک نام بگذار.")
    initialize_database(db_path)
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    with database_connection(db_path) as connection:
        if connection.execute("SELECT 1 FROM users WHERE id = ?", (user_id,)).fetchone() is None:
            raise AuthError("کاربر پیدا نشد.")
        connection.execute(
            "INSERT INTO api_tokens(id, user_id, name, token_hash, created_at) VALUES (?, ?, ?, ?, ?)",
            (str(uuid.uuid4()), user_id, name, _token_hash(token), _now().isoformat(timespec="seconds")),
        )
    return token


def authenticate_token(token: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """The user a token belongs to, or None (unknown / revoked token, disabled user)."""
    if not token or not token.startswith(TOKEN_PREFIX):
        return None
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT u.id, u.username, u.is_admin, u.is_active, t.id AS token_id, t.revoked "
            "FROM api_tokens t JOIN users u ON u.id = t.user_id WHERE t.token_hash = ?",
            (_token_hash(token),),
        ).fetchone()
        if row is None or row["revoked"] or not row["is_active"]:
            return None
        connection.execute(
            "UPDATE api_tokens SET last_used_at = ? WHERE id = ?",
            (_now().isoformat(timespec="seconds"), row["token_id"]),
        )
    return {"id": row["id"], "username": row["username"], "is_admin": bool(row["is_admin"])}


def list_api_tokens(user_id: str | None = None, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    initialize_database(db_path)
    sql = ("SELECT t.id, t.name, t.created_at, t.last_used_at, t.revoked, u.username "
           "FROM api_tokens t JOIN users u ON u.id = t.user_id")
    params: tuple = ()
    if user_id:
        sql += " WHERE t.user_id = ?"
        params = (user_id,)
    with database_connection(db_path) as connection:
        rows = connection.execute(sql + " ORDER BY t.created_at DESC", params).fetchall()
    return [dict(row) for row in rows]


def revoke_api_token(token_id: str, db_path: str | Path | None = None) -> bool:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        return connection.execute("UPDATE api_tokens SET revoked = 1 WHERE id = ?", (token_id,)).rowcount > 0
