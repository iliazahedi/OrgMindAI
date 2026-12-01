"""Manage users and their access (used when ORGMIND_REQUIRE_LOGIN=1).

    python scripts/manage_users.py create-user ali --admin
    python scripts/manage_users.py create-user sara
    python scripts/manage_users.py grant sara "نام سازمان" editor
    python scripts/manage_users.py revoke sara "نام سازمان"
    python scripts/manage_users.py set-password sara
    python scripts/manage_users.py deactivate sara      # or: activate sara
    python scripts/manage_users.py set-limits sara 20 300       # questions per day / per 30 days (0 = unlimited)
    python scripts/manage_users.py telegram-code sara           # one-time code for linking Telegram
    python scripts/manage_users.py delete-user sara
    python scripts/manage_users.py list
    python scripts/manage_users.py create-token sara "اسکریپت گزارش"   # API token (shown once)
    python scripts/manage_users.py list-tokens
    python scripts/manage_users.py revoke-token <token-id>

Roles: viewer (ask questions) < editor (upload/edit documents) < admin (delete, manage).
Passwords are asked interactively so they do not end up in the shell history.
"""
from __future__ import annotations

import argparse
import getpass
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orgmind import auth, quota, telegram_links  # noqa: E402
from orgmind.database import initialize_database, list_organizations  # noqa: E402


def _user_id(username: str) -> str:
    for user in auth.list_users():
        if user["username"].lower() == username.lower():
            return user["id"]
    raise SystemExit(f"کاربر پیدا نشد: {username}")


def _org_id(value: str) -> str:
    for org in list_organizations():
        if value in (org["id"], org["name"]):
            return org["id"]
    raise SystemExit(f"سازمان پیدا نشد: {value}")


def _ask_password() -> str:
    first = getpass.getpass("رمز عبور: ")
    if first != getpass.getpass("تکرار رمز عبور: "):
        raise SystemExit("دو رمز یکسان نیستند.")
    return first


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create-user")
    create.add_argument("username")
    create.add_argument("--admin", action="store_true", help="administrator of every organization")
    grant = sub.add_parser("grant")
    grant.add_argument("username")
    grant.add_argument("organization")
    grant.add_argument("role", choices=sorted(auth.ROLE_RANK, key=auth.ROLE_RANK.get))
    revoke = sub.add_parser("revoke")
    revoke.add_argument("username")
    revoke.add_argument("organization")
    for name in ("set-password", "deactivate", "activate"):
        sub.add_parser(name).add_argument("username")
    sub.add_parser("list")
    limits = sub.add_parser("set-limits")
    limits.add_argument("username")
    limits.add_argument("daily", type=int)
    limits.add_argument("monthly", type=int)
    for name in ("telegram-code", "delete-user"):
        sub.add_parser(name).add_argument("username")
    token = sub.add_parser("create-token")
    token.add_argument("username")
    token.add_argument("name")
    sub.add_parser("list-tokens")
    sub.add_parser("revoke-token").add_argument("token_id")
    args = parser.parse_args()

    initialize_database()
    try:
        if args.command == "create-user":
            auth.create_user(args.username, _ask_password(), is_admin=args.admin)
            print("کاربر ساخته شد.")
        elif args.command == "grant":
            auth.grant_access(_user_id(args.username), _org_id(args.organization), args.role)
            print("دسترسی ثبت شد.")
        elif args.command == "revoke":
            auth.revoke_access(_user_id(args.username), _org_id(args.organization))
            print("دسترسی حذف شد.")
        elif args.command == "set-password":
            auth.set_password(_user_id(args.username), _ask_password())
            print("رمز عبور تغییر کرد.")
        elif args.command in ("deactivate", "activate"):
            auth.set_user_active(_user_id(args.username), args.command == "activate")
            print("انجام شد.")
        elif args.command == "set-limits":
            user_id = _user_id(args.username)
            current = quota.get_limits(user_id)
            quota.set_limits(user_id, daily=args.daily, monthly=args.monthly, expires_at=current["expires_at"],
                             web_allowed=current["web_allowed"], telegram_allowed=current["telegram_allowed"])
            print("سقف‌ها ثبت شد.")
        elif args.command == "telegram-code":
            print("کد اتصال (۳۰ دقیقه اعتبار، یک‌بار مصرف). کاربر باید به بات بفرستد: /start کد\n")
            print(telegram_links.create_link_code(_user_id(args.username)))
        elif args.command == "delete-user":
            print(f"کاربر «{auth.delete_user(_user_id(args.username))}» حذف شد.")
        elif args.command == "create-token":
            value = auth.create_api_token(_user_id(args.username), args.name)
            print("توکن ساخته شد. آن را همین حالا ذخیره کن؛ دوباره نمایش داده نمی‌شود:\n")
            print(value)
        elif args.command == "list-tokens":
            for t in auth.list_api_tokens():
                state = "revoked" if t["revoked"] else "active"
                print(f"{t['id']}  {t['username']:16} {t['name']:24} {state:8} last used: {t['last_used_at'] or '-'}")
        elif args.command == "revoke-token":
            print("توکن باطل شد." if auth.revoke_api_token(args.token_id) else "توکن پیدا نشد.")
        else:
            for user in auth.list_users():
                flags = ("admin " if user["is_admin"] else "") + ("" if user["is_active"] else "disabled")
                print(f"{user['username']:24} {flags}")
    except (auth.AuthError, ValueError, telegram_links.LinkError) as exc:
        raise SystemExit(str(exc)) from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
