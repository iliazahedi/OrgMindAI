"""Per-user usage limits: questions per day, per 30 days, account expiry, allowed channels.

0 means «unlimited». Global administrators are never limited. A day starts at local
midnight; the offset is ``ORGMIND_TZ_OFFSET_MINUTES`` (default 210 = UTC+03:30, Iran). The
«monthly» limit is a rolling window of the last 30 days, which avoids calendar edge cases.

Only questions that gave the user something count: «answered» and «no_evidence». Model
errors and invalid questions are free. Questions asked through the REST API are logged as
``api:<user>`` and are counted for ``<user>`` too.
"""
from __future__ import annotations

import os
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any

from .database import database_connection, initialize_database

COUNTED_STATUSES = ("answered", "no_evidence")
MONTH_DAYS = 30


class QuotaError(Exception):
    """The user may not ask right now. ``code`` is machine readable, ``message`` is Persian."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def _int_env(name: str, default: int, minimum: int = 0) -> int:
    try:
        return max(minimum, int(os.getenv(name, str(default)).strip()))
    except ValueError:
        return default


def tz_offset() -> timedelta:
    return timedelta(minutes=_int_env("ORGMIND_TZ_OFFSET_MINUTES", 210, minimum=-720))


META_DAILY = "default_daily_limit"
META_MONTHLY = "default_monthly_limit"


def default_limits(db_path: str | Path | None = None) -> dict[str, int]:
    """Limits given to a user that has no row of their own (0 = unlimited).

    The admin panel stores them in the database so every running program (web, bot, API) sees a
    change at once; ORGMIND_DEFAULT_DAILY_LIMIT / _MONTHLY_LIMIT in .env are only the fallback.
    """
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        stored = dict(connection.execute(
            "SELECT key, value FROM meta WHERE key IN (?, ?)", (META_DAILY, META_MONTHLY)).fetchall())

    def pick(meta_key: str, env_name: str) -> int:
        try:
            return max(0, int(stored[meta_key]))
        except (KeyError, ValueError):
            return _int_env(env_name, 0)

    return {"daily": pick(META_DAILY, "ORGMIND_DEFAULT_DAILY_LIMIT"),
            "monthly": pick(META_MONTHLY, "ORGMIND_DEFAULT_MONTHLY_LIMIT")}


def set_default_limits(daily: int, monthly: int, db_path: str | Path | None = None) -> None:
    daily, monthly = int(daily or 0), int(monthly or 0)
    if daily < 0 or monthly < 0 or (daily and monthly and daily > monthly):
        raise ValueError("سقف‌ها نباید منفی باشند و سقف روزانه از سقف ماهانه بیشتر نباشد.")
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        connection.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (META_DAILY, str(daily)))
        connection.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (META_MONTHLY, str(monthly)))


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def local_now(now: datetime | None = None) -> datetime:
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc) + tz_offset()


def day_start_utc(now: datetime | None = None) -> datetime:
    """The UTC moment of the last local midnight."""
    local = local_now(now)
    midnight_local = datetime.combine(local.date(), dtime.min)
    return (midnight_local - tz_offset()).replace(tzinfo=timezone.utc)


def month_start_utc(now: datetime | None = None) -> datetime:
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc) - timedelta(days=MONTH_DAYS)


# ---------------------------------------------------------------- limits

def get_limits(user_id: str, db_path: str | Path | None = None) -> dict[str, Any]:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute("SELECT * FROM user_limits WHERE user_id = ?", (user_id,)).fetchone()
    if row is None:
        defaults = default_limits(db_path)
        return {"daily": defaults["daily"], "monthly": defaults["monthly"], "expires_at": None,
                "web_allowed": True, "telegram_allowed": True, "custom": False}
    return {"daily": row["daily_limit"], "monthly": row["monthly_limit"], "expires_at": row["expires_at"],
            "web_allowed": bool(row["web_allowed"]), "telegram_allowed": bool(row["telegram_allowed"]),
            "custom": True}


def _clean_expiry(value: str | date | None) -> str | None:
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        value = value.date()
    if isinstance(value, date):
        return value.isoformat()
    try:
        return date.fromisoformat(str(value).strip()).isoformat()
    except ValueError as exc:
        raise ValueError("تاریخ انقضا باید به شکل 2026-12-31 باشد.") from exc


def set_limits(
    user_id: str, *, daily: int = 0, monthly: int = 0, expires_at: str | date | None = None,
    web_allowed: bool = True, telegram_allowed: bool = True, db_path: str | Path | None = None,
) -> None:
    daily, monthly = int(daily or 0), int(monthly or 0)
    if daily < 0 or monthly < 0:
        raise ValueError("سقف مصرف نمی‌تواند منفی باشد (۰ یعنی نامحدود).")
    if daily and monthly and daily > monthly:
        raise ValueError("سقف روزانه نمی‌تواند از سقف ماهانه بیشتر باشد.")
    expiry = _clean_expiry(expires_at)
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        if connection.execute("SELECT 1 FROM users WHERE id = ?", (user_id,)).fetchone() is None:
            raise ValueError("کاربر پیدا نشد.")
        connection.execute(
            "INSERT INTO user_limits(user_id, daily_limit, monthly_limit, expires_at, web_allowed, telegram_allowed) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(user_id) DO UPDATE SET daily_limit = excluded.daily_limit, "
            "monthly_limit = excluded.monthly_limit, expires_at = excluded.expires_at, "
            "web_allowed = excluded.web_allowed, telegram_allowed = excluded.telegram_allowed",
            (user_id, daily, monthly, expiry, 1 if web_allowed else 0, 1 if telegram_allowed else 0),
        )


# ---------------------------------------------------------------- usage

_COUNT_SQL = (
    "SELECT COUNT(*) AS n FROM qa_log WHERE username IN (?, ?) AND ts >= ? "
    "AND status IN ({marks})".format(marks=",".join("?" * len(COUNTED_STATUSES)))
)


def usage(username: str, db_path: str | Path | None = None, now: datetime | None = None) -> dict[str, int]:
    """Counted questions of one user: since local midnight and in the last 30 days."""
    initialize_database(db_path)
    names = (username, f"api:{username}")
    with database_connection(db_path) as connection:
        today = connection.execute(_COUNT_SQL, (*names, _iso(day_start_utc(now)), *COUNTED_STATUSES)).fetchone()["n"]
        month = connection.execute(_COUNT_SQL, (*names, _iso(month_start_utc(now)), *COUNTED_STATUSES)).fetchone()["n"]
    return {"today": today, "month": month}


def usage_by_user(days: int = 30, db_path: str | Path | None = None) -> dict[str, dict[str, int]]:
    """{username: {"today": n, "month": n, "period": n}} for every user that asked something."""
    initialize_database(db_path)
    marks = ",".join("?" * len(COUNTED_STATUSES))
    since = {
        "today": _iso(day_start_utc()),
        "month": _iso(month_start_utc()),
        "period": _iso(datetime.now(timezone.utc) - timedelta(days=max(1, days))),
    }
    result: dict[str, dict[str, int]] = {}
    with database_connection(db_path) as connection:
        for key, cutoff in since.items():
            rows = connection.execute(
                f"SELECT CASE WHEN username LIKE 'api:%' THEN SUBSTR(username, 5) ELSE username END AS name, "
                f"COUNT(*) AS n FROM qa_log WHERE ts >= ? AND status IN ({marks}) AND username IS NOT NULL "
                f"GROUP BY name",
                (cutoff, *COUNTED_STATUSES),
            ).fetchall()
            for row in rows:
                result.setdefault(row["name"], {"today": 0, "month": 0, "period": 0})[key] = row["n"]
    return result


def daily_counts_all(days: int = 14, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Questions per local day over all organizations, split by channel (oldest day first)."""
    initialize_database(db_path)
    days = max(1, min(int(days), 365))
    start = day_start_utc() - timedelta(days=days - 1)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT ts, channel FROM qa_log WHERE ts >= ?", (_iso(start),)
        ).fetchall()
    offset = tz_offset()
    table: dict[str, dict[str, Any]] = {}
    for index in range(days):
        day = (start + offset + timedelta(days=index)).date().isoformat()
        table[day] = {"date": day, "web": 0, "telegram": 0, "api": 0}
    for row in rows:
        moment = datetime.fromisoformat(row["ts"]) + offset
        entry = table.get(moment.date().isoformat())
        if entry is not None:
            entry[row["channel"] if row["channel"] in ("web", "telegram", "api") else "web"] += 1
    return list(table.values())


def status(user: dict[str, Any], db_path: str | Path | None = None, now: datetime | None = None) -> dict[str, Any]:
    """Limits + usage + what is left, for display (admins and the local user are unlimited)."""
    if user.get("id") is None or user.get("is_admin"):
        used = usage(user["username"], db_path, now) if user.get("username") else {"today": 0, "month": 0}
        return {"daily": 0, "monthly": 0, "used_today": used["today"], "used_month": used["month"],
                "left_today": None, "left_month": None, "expires_at": None,
                "web_allowed": True, "telegram_allowed": True, "unlimited": True}
    limits = get_limits(user["id"], db_path)
    used = usage(user["username"], db_path, now)
    return {
        "daily": limits["daily"], "monthly": limits["monthly"],
        "used_today": used["today"], "used_month": used["month"],
        "left_today": max(0, limits["daily"] - used["today"]) if limits["daily"] else None,
        "left_month": max(0, limits["monthly"] - used["month"]) if limits["monthly"] else None,
        "expires_at": limits["expires_at"], "web_allowed": limits["web_allowed"],
        "telegram_allowed": limits["telegram_allowed"],
        "unlimited": not limits["daily"] and not limits["monthly"],
    }


def check(
    user: dict[str, Any], channel: str = "web", db_path: str | Path | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Raise QuotaError when the user may not ask a question now; otherwise return status()."""
    info = status(user, db_path, now)
    if user.get("id") is None or user.get("is_admin"):
        return info
    if channel == "web" and not info["web_allowed"]:
        raise QuotaError("channel", "استفاده از وب برای حساب تو بسته شده است.")
    if channel == "telegram" and not info["telegram_allowed"]:
        raise QuotaError("channel", "استفاده از تلگرام برای حساب تو بسته شده است.")
    if info["expires_at"]:
        last_day = date.fromisoformat(info["expires_at"])
        if local_now(now).date() > last_day:
            raise QuotaError("expired", f"اعتبار حساب تو در تاریخ {info['expires_at']} تمام شده است؛ با مدیر تماس بگیر.")
    if info["daily"] and info["used_today"] >= info["daily"]:
        raise QuotaError("daily", f"سقف پرسش امروز ({info['daily']} پرسش) تمام شد؛ فردا دوباره امتحان کن.")
    if info["monthly"] and info["used_month"] >= info["monthly"]:
        raise QuotaError("monthly", f"سقف ماهانهٔ پرسش ({info['monthly']} پرسش در ۳۰ روز) تمام شد.")
    return info


def describe(info: dict[str, Any]) -> str:
    """One Persian line for chat/sidebar: «امروز ۳ از ۱۰ — ۳۰ روز اخیر ۱۲ از ۲۰۰»."""
    if info.get("unlimited"):
        return f"امروز {info['used_today']} پرسش (بدون سقف)"
    parts = []
    parts.append(f"امروز {info['used_today']} از {info['daily']}" if info["daily"] else f"امروز {info['used_today']}")
    parts.append(f"۳۰ روز اخیر {info['used_month']} از {info['monthly']}" if info["monthly"]
                 else f"۳۰ روز اخیر {info['used_month']}")
    if info.get("expires_at"):
        parts.append(f"اعتبار تا {info['expires_at']}")
    return " — ".join(parts)
