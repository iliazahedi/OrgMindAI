"""Which Telegram account belongs to which OrgMind user (plus one-time link codes).

A user never types a password into Telegram. Instead an administrator (or the user, in the web
interface) creates a short one-time code; sending ``/start CODE`` to the bot links the chat to
that user. Codes are stored only as SHA-256 hashes, expire after 30 minutes and work once.
"""
from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .database import database_connection, initialize_database

CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"
CODE_LENGTH = 8
CODE_PREFIX = "OM-"
CODE_TTL_MINUTES = 30
HEARTBEAT_KEY = "telegram_heartbeat"
BOT_NAME_KEY = "telegram_bot_username"


class LinkError(ValueError):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


def normalize_code(code: str) -> str:
    text = "".join(ch for ch in (code or "").upper() if ch.isalnum())
    if text.startswith("OM"):
        text = text[2:]
    return text


def _hash(code: str) -> str:
    return hashlib.sha256(normalize_code(code).encode("utf-8")).hexdigest()


def create_link_code(user_id: str, db_path: str | Path | None = None, ttl_minutes: int = CODE_TTL_MINUTES) -> str:
    """A fresh code for ``user_id`` (older unused codes of the same user stop working)."""
    initialize_database(db_path)
    raw = "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))
    with database_connection(db_path) as connection:
        if connection.execute("SELECT 1 FROM users WHERE id = ? AND is_active = 1", (user_id,)).fetchone() is None:
            raise LinkError("کاربر پیدا نشد یا غیرفعال است.")
        connection.execute("DELETE FROM link_codes WHERE user_id = ?", (user_id,))
        connection.execute(
            "INSERT INTO link_codes(code_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
            (_hash(raw), user_id, _iso(_now()), _iso(_now() + timedelta(minutes=ttl_minutes))),
        )
    return CODE_PREFIX + raw


def redeem_link_code(
    code: str, chat_id: int, telegram_username: str | None = None, db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Link ``chat_id`` to the user the code was made for; returns that user (id, username, is_admin)."""
    if len(normalize_code(code)) != CODE_LENGTH:
        raise LinkError("کد نامعتبر است.")
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT c.user_id, c.expires_at, c.used, u.username, u.is_admin, u.is_active "
            "FROM link_codes c JOIN users u ON u.id = c.user_id WHERE c.code_hash = ?",
            (_hash(code),),
        ).fetchone()
        if row is None or row["used"]:
            raise LinkError("کد نامعتبر است یا قبلاً استفاده شده.")
        if datetime.fromisoformat(row["expires_at"]) < _now():
            raise LinkError("مهلت کد تمام شده؛ یک کد تازه از مدیر یا از بخش «حساب من» بگیر.")
        if not row["is_active"]:
            raise LinkError("این حساب غیرفعال است.")
        connection.execute("UPDATE link_codes SET used = 1 WHERE code_hash = ?", (_hash(code),))
        # one Telegram account per user, one user per Telegram account
        connection.execute("DELETE FROM telegram_links WHERE user_id = ? OR chat_id = ?", (row["user_id"], chat_id))
        connection.execute(
            "INSERT INTO telegram_links(chat_id, user_id, telegram_username, linked_at) VALUES (?, ?, ?, ?)",
            (chat_id, row["user_id"], telegram_username, _iso(_now())),
        )
    return {"id": row["user_id"], "username": row["username"], "is_admin": bool(row["is_admin"])}


def get_link(chat_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    """The linked, still active user of a chat (with ``active_org_id``), or None."""
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT l.chat_id, l.active_org_id, l.telegram_username, u.id, u.username, u.is_admin, u.is_active "
            "FROM telegram_links l JOIN users u ON u.id = l.user_id WHERE l.chat_id = ?",
            (chat_id,),
        ).fetchone()
    if row is None or not row["is_active"]:
        return None
    return {"chat_id": row["chat_id"], "active_org_id": row["active_org_id"],
            "telegram_username": row["telegram_username"],
            "user": {"id": row["id"], "username": row["username"], "is_admin": bool(row["is_admin"])}}


def link_for_user(user_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT chat_id, telegram_username, linked_at FROM telegram_links WHERE user_id = ?", (user_id,)
        ).fetchone()
    return dict(row) if row else None


def list_links(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT l.chat_id, l.telegram_username, l.linked_at, u.username FROM telegram_links l "
            "JOIN users u ON u.id = l.user_id ORDER BY u.username"
        ).fetchall()
    return [dict(row) for row in rows]


def unlink_user(user_id: str, db_path: str | Path | None = None) -> bool:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        connection.execute("DELETE FROM link_codes WHERE user_id = ?", (user_id,))
        return connection.execute("DELETE FROM telegram_links WHERE user_id = ?", (user_id,)).rowcount > 0


def unlink_chat(chat_id: int, db_path: str | Path | None = None) -> bool:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        return connection.execute("DELETE FROM telegram_links WHERE chat_id = ?", (chat_id,)).rowcount > 0


def set_active_org(chat_id: int, organization_id: str | None, db_path: str | Path | None = None) -> None:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        connection.execute(
            "UPDATE telegram_links SET active_org_id = ? WHERE chat_id = ?", (organization_id, chat_id)
        )


# ---------------------------------------------------------------- bot status (shown in the admin panel)

def write_heartbeat(bot_username: str | None = None, db_path: str | Path | None = None) -> None:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        connection.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (HEARTBEAT_KEY, _iso(_now())))
        if bot_username:
            connection.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (BOT_NAME_KEY, bot_username))


def bot_status(db_path: str | Path | None = None, fresh_seconds: int = 90) -> dict[str, Any]:
    """{"running": bool, "last_seen": iso|None, "username": str|None} from the bot's heartbeat."""
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = dict(connection.execute(
            "SELECT key, value FROM meta WHERE key IN (?, ?)", (HEARTBEAT_KEY, BOT_NAME_KEY)).fetchall())
    seen = rows.get(HEARTBEAT_KEY)
    running = bool(seen) and (_now() - datetime.fromisoformat(seen)).total_seconds() <= fresh_seconds
    return {"running": running, "last_seen": seen, "username": rows.get(BOT_NAME_KEY)}
