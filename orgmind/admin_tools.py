"""Account management used by the admin panel (no Streamlit in here, so it can be tested)."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from . import audit, auth, quota, telegram_links
from .database import list_organizations

ROLE_LABELS = {"viewer": "مشاهده‌گر", "editor": "ویرایشگر", "admin": "مدیر سازمان"}


def create_account(
    username: str, password: str | None = None, *, daily: int | None = None, monthly: int | None = None,
    expires_at: str | date | None = None, is_admin: bool = False, organizations: dict[str, str] | None = None,
    actor: str | None = None, db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Create a user with limits and organization roles in one step.

    ``password=None`` generates one. ``daily``/``monthly`` default to the configured defaults.
    Returns ``{"id", "username", "password"}``; the password is not stored anywhere in plain text.
    Raises auth.AuthError / ValueError (nothing is created when the limits are invalid).
    """
    defaults = quota.default_limits(db_path)
    daily = defaults["daily"] if daily is None else daily
    monthly = defaults["monthly"] if monthly is None else monthly
    # validate the limits first so a bad value does not leave a half-created user behind
    if int(daily) < 0 or int(monthly) < 0 or (daily and monthly and daily > monthly):
        raise ValueError("سقف‌ها باید بزرگ‌تر یا مساوی صفر باشند و سقف روزانه از سقف ماهانه بیشتر نباشد.")
    quota._clean_expiry(expires_at)
    password = password or auth.generate_password()
    user_id = auth.create_user(username, password, is_admin=is_admin, db_path=db_path)
    quota.set_limits(user_id, daily=daily, monthly=monthly, expires_at=expires_at, db_path=db_path)
    for org_id, role in (organizations or {}).items():
        if role:
            auth.grant_access(user_id, org_id, role, db_path)
    audit.log_event("create_user", username=actor, detail=username, db_path=db_path)
    return {"id": user_id, "username": username.strip(), "password": password}


def user_org_roles(user_id: str, db_path: str | Path | None = None) -> dict[str, str]:
    """{organization_id: role} of the explicit memberships of a user."""
    user = auth.get_user(user_id, db_path)
    if user is None:
        return {}
    return {o["id"]: o["role"] for o in auth.list_user_organizations({**user, "is_admin": False}, db_path)}


def set_user_orgs(
    user_id: str, roles: dict[str, str | None], actor: str | None = None, db_path: str | Path | None = None,
) -> None:
    """Apply {organization_id: role or None}; None removes the access."""
    for org_id, role in roles.items():
        if role:
            auth.grant_access(user_id, org_id, role, db_path)
        else:
            auth.revoke_access(user_id, org_id, db_path)
    audit.log_event("set_access", username=actor, detail=str(user_id), db_path=db_path)


def user_overview(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """One row per user with limits, usage and Telegram state (for the table in the panel)."""
    usage = quota.usage_by_user(30, db_path)
    linked = {item["username"].lower() for item in telegram_links.list_links(db_path)}
    orgs = {o["id"] for o in list_organizations(db_path)}
    rows = []
    for user in auth.list_users(db_path):
        limits = quota.get_limits(user["id"], db_path)
        used = usage.get(user["username"], {"today": 0, "month": 0})
        member_of = len(orgs) if user["is_admin"] else len(user_org_roles(user["id"], db_path))
        rows.append({
            "id": user["id"], "username": user["username"], "is_admin": bool(user["is_admin"]),
            "is_active": bool(user["is_active"]), "used_today": used["today"], "used_month": used["month"],
            "daily": limits["daily"], "monthly": limits["monthly"], "expires_at": limits["expires_at"],
            "telegram": user["username"].lower() in linked, "organizations": member_of,
            "web_allowed": limits["web_allowed"], "telegram_allowed": limits["telegram_allowed"],
        })
    return rows
