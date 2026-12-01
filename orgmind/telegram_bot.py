"""Telegram bot for OrgMind (long polling, no extra packages).

    python -m orgmind.telegram_bot          # or: bot.bat

Users ask questions in a private chat and get the same sourced answers as in the web
interface. Editors can send files to add them to the knowledge base. Administrators can
manage users from the chat (/users, /adduser, /limit, /disable, /enable, /code, /stats).

Linking: nobody types a password into Telegram. An administrator (admin panel or /code)
or the user (web interface, «حساب من») creates a one-time code, and ``/start CODE`` links
the chat to that account. Usage limits, roles and organizations are the same as on the web
because every question goes through ``orgmind.service``.

Settings (.env): TELEGRAM_BOT_TOKEN (from @BotFather), TELEGRAM_PROXY (an http:// proxy, when
Telegram is not reachable directly) and TELEGRAM_API_BASE (a mirror of api.telegram.org).
"""
from __future__ import annotations

import json
import logging
import os
import secrets
import sys
import tempfile
import threading
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from . import analytics, audit, auth, quota, service, telegram_links
from .answerer import is_follow_up
from .config import MAX_UPLOAD_BYTES, SUPPORTED_EXTENSIONS
from .database import list_documents, list_organizations
from .ingest import ingest_file

logger = logging.getLogger("orgmind.telegram")

MESSAGE_LIMIT = 4000              # Telegram allows 4096 characters per message
BOT_FILE_LIMIT = 20 * 1024 * 1024  # getFile cannot download more than 20 MB
MAX_HISTORY_TURNS = 3
MAX_STORED_RESULTS = 500
CREDENTIAL_MESSAGE_SECONDS = 120   # /adduser messages (they hold a password) delete themselves
LINK_FAILURES_BEFORE_BLOCK = 5
LINK_BLOCK_SECONDS = 600
CONFIDENCE_LABELS = {"high": "🟢 اطمینان بازیابی: زیاد", "medium": "🟡 اطمینان بازیابی: متوسط",
                     "low": "🔴 اطمینان بازیابی: کم"}
COMMANDS = [
    ("start", "شروع / اتصال حساب"), ("org", "انتخاب سازمان"), ("new", "گفت‌وگوی جدید"),
    ("docs", "فهرست اسناد"), ("me", "حساب و مصرف من"), ("help", "راهنما"), ("logout", "جدا کردن تلگرام"),
]

HELP_USER = (
    "سؤالت را بنویس تا از روی اسناد سازمان پاسخ بدهم و منبع (ماده/صفحه) را هم بگویم.\n\n"
    "/org — انتخاب سازمان\n/new — شروع گفت‌وگوی جدید\n/docs — فهرست اسناد\n"
    "/me — حساب و میزان مصرف من\n/logout — جدا کردن این تلگرام از حساب\n\n"
    "اگر نقش «ویرایشگر» داری، فایل PDF/Word/Excel/تصویر بفرست تا به پایگاه دانش اضافه شود."
)
HELP_ADMIN = (
    "\n\nدستورهای مدیر:\n/users — فهرست کاربران و مصرف\n"
    "/adduser نام [سقف‌روزانه] [سقف‌ماهانه] — ساخت کاربر\n"
    "/limit نام روزانه ماهانه — تغییر سقف (۰ = نامحدود)\n"
    "/disable نام — غیرفعال کردن\n/enable نام — فعال کردن\n"
    "/code نام — کد اتصال تلگرام برای کاربر\n/stats — آمار کلی"
)
NOT_LINKED = (
    "این تلگرام هنوز به حساب OrgMind وصل نیست.\n"
    "از مدیر بخواه یک «کد اتصال» بسازد (یا در سامانه به بخش «حساب من» برو)، بعد بفرست:\n/start OM-XXXXXXXX"
)


class TelegramError(RuntimeError):
    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


# ====================================================================== HTTP client

def bot_token() -> str:
    return os.getenv("TELEGRAM_BOT_TOKEN", "").strip()


class TelegramAPI:
    """Minimal Bot API client on urllib. The token never appears in logs or error messages."""

    def __init__(self, token: str, base: str | None = None, proxy: str | None = None, timeout: float = 40):
        self.token = token
        self.base = (base or os.getenv("TELEGRAM_API_BASE", "") or "https://api.telegram.org").rstrip("/")
        proxy = proxy if proxy is not None else os.getenv("TELEGRAM_PROXY", "").strip()
        self._opener = build_opener(ProxyHandler({"http": proxy, "https": proxy})) if proxy else build_opener()
        self.timeout = timeout

    def _scrub(self, text: str) -> str:
        return text.replace(self.token, "***") if self.token else text

    def call(self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        request = Request(
            f"{self.base}/bot{self.token}/{method}",
            data=json.dumps(params or {}, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            with self._opener.open(request, timeout=timeout or self.timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            try:
                body = json.loads(exc.read().decode("utf-8"))
            except Exception:
                body = {}
            raise TelegramError(self._scrub(f"{method}: {body.get('description') or exc.reason}"), exc.code) from None
        except (URLError, OSError, ValueError) as exc:
            raise TelegramError(self._scrub(f"اتصال به تلگرام برقرار نشد ({exc})")) from None
        if not payload.get("ok"):
            raise TelegramError(self._scrub(f"{method}: {payload.get('description', 'خطای نامشخص')}"),
                                payload.get("error_code"))
        return payload.get("result")

    def download(self, file_path: str) -> bytes:
        try:
            with self._opener.open(f"{self.base}/file/bot{self.token}/{file_path}", timeout=self.timeout) as response:
                return response.read()
        except (HTTPError, URLError, OSError) as exc:
            raise TelegramError(self._scrub(f"دریافت فایل ناموفق بود ({exc})")) from None


# ====================================================================== formatting

def split_message(text: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """Cut a long text into Telegram-sized pieces, preferably at line breaks."""
    text = (text or "").strip()
    if not text:
        return ["…"]
    pieces: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = text.rfind(" ", 0, limit)
        if cut < limit // 2:
            cut = limit
        pieces.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    pieces.append(text)
    return pieces


def _location(source: dict[str, Any]) -> str:
    parts = []
    if source.get("page_number") is not None:
        parts.append(f"صفحه {source['page_number']}")
    if source.get("section_label"):
        parts.append(str(source["section_label"]))
    return " — ".join(parts)


def format_sources(sources: list[dict[str, Any]], limit: int = 4) -> str:
    lines = []
    for source in sources[:limit]:
        where = _location(source)
        lines.append(f"[{source['source_id']}] {source['title']}" + (f" — {where}" if where else ""))
    return "📚 منابع:\n" + "\n".join(lines) if lines else ""


def format_result(result: dict[str, Any], cached: bool = False) -> str:
    """The chat text for one answer result (plain text: no markup to break on odd characters)."""
    status = result.get("status")
    text = result.get("answer", "")
    if status != "answered":
        extra = format_sources(result.get("sources") or []) if status == "ai_error" else ""
        return "⚠️ " + text + (f"\n\n{extra}" if extra else "")
    parts = [text]
    for warning in (result.get("warnings") or [])[:2]:
        parts.append(f"⚠️ {warning}")
    footer = [label for label in (CONFIDENCE_LABELS.get(result.get("confidence")),
                                  "⚡ پاسخ ذخیره‌شده" if cached else None) if label]
    if footer:
        parts.append(" · ".join(footer))
    sources = format_sources(result.get("sources") or [])
    if sources:
        parts.append(sources)
    return "\n\n".join(parts)


def _keyboard(rows: list[list[tuple[str, str]]]) -> dict[str, Any]:
    return {"inline_keyboard": [[{"text": text, "callback_data": data} for text, data in row] for row in rows]}


# ====================================================================== the bot

class OrgMindBot:
    def __init__(self, api: Any, *, db_path: str | Path | None = None, workers: int = 4):
        self.api = api
        self.db_path = db_path
        self.bot_username: str | None = None
        self._pool = ThreadPoolExecutor(max_workers=workers) if workers > 0 else None
        self._histories: dict[int, list[dict[str, str]]] = {}
        self._results: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._link_failures: dict[int, list[float]] = defaultdict(list)
        self._chat_locks: dict[int, threading.Lock] = defaultdict(threading.Lock)
        self._state_lock = threading.Lock()
        self.stop_event = threading.Event()

    # ---------------------------------------------------------------- Telegram helpers

    def _safe(self, method: str, params: dict[str, Any] | None = None) -> Any:
        try:
            return self.api.call(method, params)
        except Exception as exc:
            logger.warning("telegram %s failed: %s", method, exc)
            return None

    def send(self, chat_id: int, text: str, markup: dict[str, Any] | None = None) -> Any:
        """Send ``text`` (split if long); the keyboard goes under the last piece. Returns that message."""
        pieces = split_message(text)
        sent = None
        for index, piece in enumerate(pieces):
            params: dict[str, Any] = {"chat_id": chat_id, "text": piece}
            if markup and index == len(pieces) - 1:
                params["reply_markup"] = markup
            sent = self._safe("sendMessage", params)
        return sent

    @contextmanager
    def _typing(self, chat_id: int):
        done = threading.Event()

        def loop() -> None:
            while not done.is_set():
                self._safe("sendChatAction", {"chat_id": chat_id, "action": "typing"})
                done.wait(4)

        thread = threading.Thread(target=loop, daemon=True)
        thread.start()
        try:
            yield
        finally:
            done.set()

    def _delete_later(self, chat_id: int, sent: Any, seconds: int = CREDENTIAL_MESSAGE_SECONDS) -> None:
        if not sent or not isinstance(sent, dict) or "message_id" not in sent:
            return
        timer = threading.Timer(
            seconds, lambda: self._safe("deleteMessage", {"chat_id": chat_id, "message_id": sent["message_id"]}))
        timer.daemon = True
        timer.start()

    # ---------------------------------------------------------------- dispatch

    def handle_update(self, update: dict[str, Any]) -> None:
        """Process one Telegram update. Never raises."""
        chat_id = None
        try:
            if "callback_query" in update:
                query = update["callback_query"]
                chat_id = (query.get("message") or {}).get("chat", {}).get("id")
                self._on_callback(query)
                return
            message = update.get("message")
            if not message or (message.get("chat") or {}).get("type") != "private":
                return
            chat_id = message["chat"]["id"]
            text = (message.get("text") or "").strip()
            if text.startswith("/"):
                self._on_command(chat_id, message, text)
            elif message.get("document") or message.get("photo"):
                self._on_file(chat_id, message)
            elif text:
                self._on_text(chat_id, message, text)
            else:
                self.send(chat_id, "فقط متن یا فایل می‌توانم بخوانم.")
        except Exception:
            logger.exception("update failed")
            if chat_id is not None:
                self.send(chat_id, "خطای داخلی پیش آمد؛ دوباره امتحان کن. اگر تکرار شد به مدیر خبر بده.")

    def _chat_of(self, update: dict[str, Any]) -> int:
        message = update.get("message") or (update.get("callback_query") or {}).get("message") or {}
        return (message.get("chat") or {}).get("id", 0)

    def process_updates(self, updates: list[dict[str, Any]]) -> None:
        """Handle a batch: in the pool (per-chat order kept) or inline when workers=0."""
        for update in updates:
            if self._pool is None:
                self.handle_update(update)
                continue
            chat_id = self._chat_of(update)

            def run(upd=update, cid=chat_id) -> None:
                with self._chat_locks[cid]:
                    self.handle_update(upd)

            self._pool.submit(run)

    # ---------------------------------------------------------------- account helpers

    def _link(self, chat_id: int) -> dict[str, Any] | None:
        return telegram_links.get_link(chat_id, self.db_path)

    def _organizations(self, user: dict[str, Any]) -> list[dict[str, Any]]:
        return auth.list_user_organizations(user, self.db_path)

    def _org_name(self, org_id: str | None) -> str:
        return next((o["name"] for o in list_organizations(self.db_path) if o["id"] == org_id), "—")

    def _resolve_org(self, chat_id: int, link: dict[str, Any]) -> str | None:
        """The chat's organization; picks the only one automatically, or shows the picker."""
        orgs = self._organizations(link["user"])
        if not orgs:
            self.send(chat_id, "هنوز به هیچ سازمانی دسترسی نداری؛ از مدیر بخواه دسترسی بدهد.")
            return None
        ids = {o["id"] for o in orgs}
        current = link.get("active_org_id")
        if current in ids:
            return current
        if len(orgs) == 1:
            telegram_links.set_active_org(chat_id, orgs[0]["id"], self.db_path)
            return orgs[0]["id"]
        self._send_org_picker(chat_id, orgs, None)
        return None

    def _send_org_picker(self, chat_id: int, orgs: list[dict[str, Any]], current: str | None) -> None:
        rows = [[(("✅ " if o["id"] == current else "") + o["name"], f"org:{o['id']}")] for o in orgs]
        self.send(chat_id, "با کدام سازمان کار کنیم؟", _keyboard(rows))

    # ---------------------------------------------------------------- commands

    def _on_command(self, chat_id: int, message: dict[str, Any], text: str) -> None:
        head, _, argument = text.partition(" ")
        command = head[1:].split("@")[0].lower()
        argument = argument.strip()
        if command in {"start", "link"}:
            return self._cmd_start(chat_id, message, argument)
        link = self._link(chat_id)
        if command == "help":
            suffix = HELP_ADMIN if link and link["user"]["is_admin"] else ""
            return self.send(chat_id, (HELP_USER if link else NOT_LINKED) + suffix)
        if link is None:
            return self.send(chat_id, NOT_LINKED)
        user = link["user"]
        handlers: dict[str, Callable[[], Any]] = {
            "org": lambda: self._cmd_org(chat_id, link),
            "new": lambda: self._cmd_new(chat_id),
            "docs": lambda: self._cmd_docs(chat_id, link),
            "me": lambda: self._cmd_me(chat_id, link),
            "logout": lambda: self._cmd_logout(chat_id, user),
        }
        admin_handlers: dict[str, Callable[[], Any]] = {
            "users": lambda: self._cmd_users(chat_id),
            "adduser": lambda: self._cmd_adduser(chat_id, link, argument),
            "limit": lambda: self._cmd_limit(chat_id, user, argument),
            "disable": lambda: self._cmd_set_active(chat_id, user, argument, False),
            "enable": lambda: self._cmd_set_active(chat_id, user, argument, True),
            "code": lambda: self._cmd_code(chat_id, argument),
            "stats": lambda: self._cmd_stats(chat_id),
        }
        if command in handlers:
            return handlers[command]()
        if command in admin_handlers:
            if not user["is_admin"]:
                return self.send(chat_id, "این دستور فقط برای مدیر است.")
            return admin_handlers[command]()
        self.send(chat_id, "این دستور را نمی‌شناسم؛ /help را بزن.")

    def _cmd_start(self, chat_id: int, message: dict[str, Any], code: str) -> None:
        link = self._link(chat_id)
        if not code:
            if link:
                return self.send(chat_id, f"سلام {link['user']['username']} 👋\n\n" + HELP_USER)
            return self.send(chat_id, "سلام 👋 من دستیار اسناد سازمان هستم.\n\n" + NOT_LINKED)
        now = time.time()
        recent = [t for t in self._link_failures[chat_id] if now - t < LINK_BLOCK_SECONDS]
        self._link_failures[chat_id] = recent
        if len(recent) >= LINK_FAILURES_BEFORE_BLOCK:
            return self.send(chat_id, "تلاش‌های ناموفق زیاد بود؛ ده دقیقه بعد دوباره امتحان کن.")
        try:
            user = telegram_links.redeem_link_code(
                code, chat_id, (message.get("from") or {}).get("username"), self.db_path)
        except telegram_links.LinkError as exc:
            self._link_failures[chat_id].append(now)
            return self.send(chat_id, f"❌ {exc}")
        self._histories.pop(chat_id, None)
        audit.log_event("telegram_link", username=user["username"], detail=f"chat {chat_id}", db_path=self.db_path)
        self.send(chat_id, f"✅ وصل شد؛ سلام {user['username']} 👋\n\n" + HELP_USER)
        orgs = self._organizations(user)
        if len(orgs) == 1:
            telegram_links.set_active_org(chat_id, orgs[0]["id"], self.db_path)
        elif len(orgs) > 1:
            self._send_org_picker(chat_id, orgs, None)

    def _cmd_org(self, chat_id: int, link: dict[str, Any]) -> None:
        orgs = self._organizations(link["user"])
        if not orgs:
            return self.send(chat_id, "هنوز به هیچ سازمانی دسترسی نداری؛ از مدیر بخواه دسترسی بدهد.")
        self._send_org_picker(chat_id, orgs, link.get("active_org_id"))

    def _cmd_new(self, chat_id: int) -> None:
        self._histories.pop(chat_id, None)
        self.send(chat_id, "گفت‌وگوی جدید شروع شد 🆕")

    def _cmd_docs(self, chat_id: int, link: dict[str, Any]) -> None:
        org_id = self._resolve_org(chat_id, link)
        if not org_id:
            return
        docs = list_documents(org_id, self.db_path)
        if not docs:
            return self.send(chat_id, "هنوز سندی برای این سازمان ثبت نشده است.")
        labels = {"active": "", "draft": " (پیش‌نویس)", "superseded": " (جایگزین‌شده)", "repealed": " (ابطال‌شده)"}
        lines = [f"• {d['title']} — نسخهٔ {d['version']}{labels.get(d['legal_status'], '')}" for d in docs[:40]]
        extra = f"\n… و {len(docs) - 40} سند دیگر" if len(docs) > 40 else ""
        self.send(chat_id, f"📄 اسناد «{self._org_name(org_id)}» ({len(docs)}):\n" + "\n".join(lines) + extra)

    def _cmd_me(self, chat_id: int, link: dict[str, Any]) -> None:
        user = link["user"]
        info = quota.status(user, self.db_path)
        lines = [f"👤 {user['username']}" + (" (مدیر کل)" if user["is_admin"] else ""),
                 f"🏢 سازمان فعال: {self._org_name(link.get('active_org_id'))}",
                 f"📊 {quota.describe(info)}"]
        self.send(chat_id, "\n".join(lines))

    def _cmd_logout(self, chat_id: int, user: dict[str, Any]) -> None:
        telegram_links.unlink_chat(chat_id, self.db_path)
        self._histories.pop(chat_id, None)
        audit.log_event("telegram_unlink", username=user["username"], db_path=self.db_path)
        self.send(chat_id, "این تلگرام از حسابت جدا شد. برای اتصال دوباره به یک کد جدید نیاز داری.")

    # ---------------------------------------------------------------- admin commands

    def _target(self, chat_id: int, name: str) -> dict[str, Any] | None:
        user = auth.find_user(name, self.db_path) if name else None
        if user is None:
            self.send(chat_id, "کاربر پیدا نشد؛ نام را دقیق بنویس (/users).")
        return user

    @staticmethod
    def _numbers(parts: list[str]) -> list[int] | None:
        try:
            values = [int(p) for p in parts]
        except ValueError:
            return None
        return values if all(v >= 0 for v in values) else None

    def _cmd_users(self, chat_id: int) -> None:
        users = auth.list_users(self.db_path)
        usage = quota.usage_by_user(30, self.db_path)
        linked = {item["username"] for item in telegram_links.list_links(self.db_path)}
        lines = []
        for item in users:
            limits = quota.get_limits(item["id"], self.db_path)
            used = usage.get(item["username"], {"today": 0, "month": 0})
            today = f"{used['today']}/{limits['daily']}" if limits["daily"] else f"{used['today']}/∞"
            month = f"{used['month']}/{limits['monthly']}" if limits["monthly"] else f"{used['month']}/∞"
            lines.append(f"{'✅' if item['is_active'] else '⛔'} {item['username']}"
                         f"{' 👑' if item['is_admin'] else ''}{' 📲' if item['username'] in linked else ''}"
                         f" — امروز {today} · ۳۰ روز {month}")
        self.send(chat_id, f"👥 کاربران ({len(users)}):\n" + "\n".join(lines)
                  + "\n\n👑 مدیر کل · 📲 تلگرام وصل است")

    def _cmd_adduser(self, chat_id: int, link: dict[str, Any], argument: str) -> None:
        parts = argument.split()
        numbers = self._numbers(parts[1:3]) if parts else None
        if not parts or len(parts) > 3 or numbers is None:
            return self.send(chat_id, "شکل درست: /adduser نام [سقف‌روزانه] [سقف‌ماهانه]\nمثال: /adduser sara 20 300")
        defaults = quota.default_limits(self.db_path)
        daily = numbers[0] if len(numbers) > 0 else defaults["daily"]
        monthly = numbers[1] if len(numbers) > 1 else defaults["monthly"]
        password = auth.generate_password()
        try:
            user_id = auth.create_user(parts[0], password, db_path=self.db_path)
            quota.set_limits(user_id, daily=daily, monthly=monthly, db_path=self.db_path)
        except (auth.AuthError, ValueError) as exc:
            return self.send(chat_id, f"❌ {exc}")
        org_id = link.get("active_org_id")
        org_line = "دسترسی به هیچ سازمانی داده نشد (از پنل مدیریت بده)."
        if org_id:
            auth.grant_access(user_id, org_id, "viewer", self.db_path)
            org_line = f"دسترسی «مشاهده‌گر» به «{self._org_name(org_id)}» داده شد."
        code = telegram_links.create_link_code(user_id, self.db_path)
        audit.log_event("create_user", username=link["user"]["username"], detail=f"{parts[0]} (telegram)",
                        db_path=self.db_path)
        sent = self.send(
            chat_id,
            f"✅ کاربر ساخته شد\nنام کاربری: {parts[0]}\nرمز وب: {password}\n"
            f"سقف: روزانه {daily or 'نامحدود'} · ۳۰ روز {monthly or 'نامحدود'}\n{org_line}\n\n"
            f"کد اتصال تلگرام (۳۰ دقیقه اعتبار):\n{code}\n\n"
            f"این پیام بعد از {CREDENTIAL_MESSAGE_SECONDS // 60} دقیقه خودکار پاک می‌شود؛ اطلاعات را همین حالا بفرست.")
        self._delete_later(chat_id, sent)

    def _cmd_limit(self, chat_id: int, admin: dict[str, Any], argument: str) -> None:
        parts = argument.split()
        numbers = self._numbers(parts[1:]) if len(parts) == 3 else None
        if numbers is None:
            return self.send(chat_id, "شکل درست: /limit نام روزانه ماهانه\nمثال: /limit sara 20 300  (۰ = نامحدود)")
        target = self._target(chat_id, parts[0])
        if target is None:
            return
        current = quota.get_limits(target["id"], self.db_path)
        try:
            quota.set_limits(target["id"], daily=numbers[0], monthly=numbers[1], expires_at=current["expires_at"],
                             web_allowed=current["web_allowed"], telegram_allowed=current["telegram_allowed"],
                             db_path=self.db_path)
        except ValueError as exc:
            return self.send(chat_id, f"❌ {exc}")
        audit.log_event("set_limits", username=admin["username"], detail=f"{target['username']}: {numbers}",
                        db_path=self.db_path)
        self.send(chat_id, f"✅ سقف {target['username']}: روزانه {numbers[0] or 'نامحدود'} · "
                           f"۳۰ روز {numbers[1] or 'نامحدود'}")

    def _cmd_set_active(self, chat_id: int, admin: dict[str, Any], name: str, active: bool) -> None:
        target = self._target(chat_id, name.strip())
        if target is None:
            return
        if not active and target["id"] == admin["id"]:
            return self.send(chat_id, "نمی‌توانی حساب خودت را غیرفعال کنی.")
        try:
            auth.set_user_active(target["id"], active, self.db_path)
        except auth.AuthError as exc:
            return self.send(chat_id, f"❌ {exc}")
        audit.log_event("enable_user" if active else "disable_user", username=admin["username"],
                        detail=target["username"], db_path=self.db_path)
        self.send(chat_id, f"{'✅ فعال شد' if active else '⛔ غیرفعال شد'}: {target['username']}")

    def _cmd_code(self, chat_id: int, name: str) -> None:
        target = self._target(chat_id, name.strip())
        if target is None:
            return
        try:
            code = telegram_links.create_link_code(target["id"], self.db_path)
        except telegram_links.LinkError as exc:
            return self.send(chat_id, f"❌ {exc}")
        sent = self.send(chat_id, f"کد اتصال {target['username']} (۳۰ دقیقه، یک‌بار مصرف):\n{code}")
        self._delete_later(chat_id, sent)

    def _cmd_stats(self, chat_id: int) -> None:
        usage = quota.usage_by_user(30, self.db_path)
        today = sum(item["today"] for item in usage.values())
        month = sum(item["month"] for item in usage.values())
        top = sorted(usage.items(), key=lambda pair: pair[1]["month"], reverse=True)[:5]
        status = telegram_links.bot_status(self.db_path)
        lines = [f"📊 پرسش‌های امروز: {today}", f"📊 ۳۰ روز اخیر: {month}",
                 f"👥 کاربران: {len(auth.list_users(self.db_path))} · 📲 وصل‌شده به تلگرام: "
                 f"{len(telegram_links.list_links(self.db_path))}"]
        if top:
            lines.append("\n🏆 پرمصرف‌ترین‌ها (۳۰ روز):")
            lines += [f"{i}. {name} — {data['month']}" for i, (name, data) in enumerate(top, start=1)]
        if not status["running"]:
            lines.append("\n(ضربان بات هنوز ثبت نشده است.)")
        self.send(chat_id, "\n".join(lines))

    # ---------------------------------------------------------------- questions

    def _remember(self, token_data: dict[str, Any]) -> str:
        token = secrets.token_urlsafe(6)
        with self._state_lock:
            self._results[token] = token_data
            while len(self._results) > MAX_STORED_RESULTS:
                self._results.popitem(last=False)
        return token

    def _on_text(self, chat_id: int, message: dict[str, Any], text: str) -> None:
        link = self._link(chat_id)
        if link is None:
            return self.send(chat_id, NOT_LINKED)
        user = link["user"]
        org_id = self._resolve_org(chat_id, link)
        if not org_id:
            return
        history = [t for t in self._histories.get(chat_id, []) if t["org"] == org_id]
        chat_history = history[-MAX_HISTORY_TURNS:] if history and is_follow_up(text) else None
        try:
            with self._typing(chat_id):
                result = service.ask(user, org_id, text, history=chat_history, channel="telegram",
                                     db_path=self.db_path)
        except service.AskDenied as exc:
            return self.send(chat_id, f"⛔ {exc.message}")
        if result.get("status") == "answered":
            turns = self._histories.setdefault(chat_id, [])
            turns.append({"org": org_id, "question": text, "answer": result["answer"]})
            del turns[:-MAX_HISTORY_TURNS * 2]
        token = self._remember({"chat_id": chat_id, "org": org_id, "question": text, "result": result,
                                "username": user["username"]})
        rows = []
        if result.get("status") == "answered":
            rows.append([("👍 مفید بود", f"fb:1:{token}"), ("👎 درست نبود", f"fb:-1:{token}")])
        extra = []
        if result.get("sources"):
            extra.append(("📖 متن منابع", f"src:{token}"))
        extra.append(("🆕 گفت‌وگوی جدید", "new"))
        rows.append(extra)
        self.send(chat_id, format_result(result, bool(result.get("cached"))), _keyboard(rows))

    # ---------------------------------------------------------------- files

    def _on_file(self, chat_id: int, message: dict[str, Any]) -> None:
        link = self._link(chat_id)
        if link is None:
            return self.send(chat_id, NOT_LINKED)
        user = link["user"]
        org_id = self._resolve_org(chat_id, link)
        if not org_id:
            return
        if not auth.has_role(user, org_id, "editor", self.db_path):
            return self.send(chat_id, "فقط «ویرایشگر» و «مدیر» می‌توانند سند اضافه کنند.")
        document = message.get("document")
        if document:
            file_id, name, size = document["file_id"], document.get("file_name") or "file", document.get("file_size") or 0
        else:
            biggest = max(message["photo"], key=lambda item: item.get("file_size") or 0)
            file_id, size = biggest["file_id"], biggest.get("file_size") or 0
            name = f"photo-{secrets.token_hex(3)}.jpg"
        name = Path(name).name
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            return self.send(chat_id, f"فرمت {suffix or 'نامشخص'} پشتیبانی نمی‌شود.")
        if size > min(BOT_FILE_LIMIT, MAX_UPLOAD_BYTES):
            return self.send(chat_id, "حجم فایل بیشتر از ۲۰ مگابایت است؛ فایل بزرگ‌تر را از طریق وب بارگذاری کن.")
        self.send(chat_id, f"⏳ در حال پردازش «{name}» …")
        temp_path = None
        try:
            with self._typing(chat_id):
                info = self.api.call("getFile", {"file_id": file_id})
                data = self.api.download(info["file_path"])
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
                    handle.write(data)
                    temp_path = Path(handle.name)
                result = ingest_file(organization_id=org_id, file_path=temp_path, title=Path(name).stem,
                                     original_filename=name, db_path=self.db_path)
        except Exception as exc:
            logger.exception("telegram upload failed")
            return self.send(chat_id, f"❌ پردازش فایل ناموفق بود: {exc}")
        finally:
            if temp_path:
                temp_path.unlink(missing_ok=True)
        audit.log_event("upload", username=user["username"], organization_id=org_id,
                        detail=f"{name} → {result['status']} (telegram)", db_path=self.db_path)
        status = result["status"]
        if status == "indexed":
            partial = bool(result.get("document")) and result["document"]["status"] == "partial"
            text = f"✅ «{name}» ثبت شد؛ {result.get('chunk_count', 0)} بخش قابل جست‌وجو." + (
                "\n⚠️ بعضی صفحه‌ها خوانده نشدند." if partial else "")
        elif status == "duplicate":
            text = f"ℹ️ «{name}» قبلاً ثبت شده است."
        else:
            text = f"❌ «{name}» ثبت نشد؛ متن قابل‌اعتمادی از فایل استخراج نشد."
        warnings = "\n".join(f"• {w}" for w in (result.get("warnings") or [])[:3])
        self.send(chat_id, text + (f"\n\n{warnings}" if warnings else ""))

    # ---------------------------------------------------------------- inline buttons

    def _on_callback(self, query: dict[str, Any]) -> None:
        query_id = query["id"]
        message = query.get("message") or {}
        chat_id = (message.get("chat") or {}).get("id")
        data = query.get("data") or ""
        link = self._link(chat_id) if chat_id is not None else None
        if link is None:
            self._safe("answerCallbackQuery", {"callback_query_id": query_id, "text": "حساب وصل نیست."})
            return
        user = link["user"]
        kind, _, rest = data.partition(":")
        if kind == "new":
            self._histories.pop(chat_id, None)
            self._safe("answerCallbackQuery", {"callback_query_id": query_id, "text": "گفت‌وگوی جدید شروع شد"})
        elif kind == "org":
            allowed = {o["id"] for o in self._organizations(user)}
            if rest not in allowed:
                self._safe("answerCallbackQuery", {"callback_query_id": query_id, "text": "دسترسی نداری."})
                return
            telegram_links.set_active_org(chat_id, rest, self.db_path)
            self._histories.pop(chat_id, None)
            self._safe("answerCallbackQuery", {"callback_query_id": query_id, "text": "سازمان انتخاب شد"})
            self.send(chat_id, f"🏢 سازمان فعال: {self._org_name(rest)}\nحالا سؤالت را بنویس.")
        elif kind == "fb":
            rating, _, token = rest.partition(":")
            stored = self._results.get(token)
            if stored is None or stored["chat_id"] != chat_id or rating not in {"1", "-1"}:
                self._safe("answerCallbackQuery", {"callback_query_id": query_id, "text": "این پاسخ دیگر در حافظه نیست."})
                return
            result = stored["result"]
            audit.save_feedback(stored["org"], stored["question"], result.get("answer", ""), int(rating),
                                username=user["username"],
                                source_ids=[s["source_id"] for s in result.get("sources", [])],
                                db_path=self.db_path)
            self._safe("answerCallbackQuery", {"callback_query_id": query_id, "text": "ممنون از بازخوردت 🙏"})
            rows = [[("📖 متن منابع", f"src:{token}")]] if result.get("sources") else []
            rows.append([("🆕 گفت‌وگوی جدید", "new")])
            self._safe("editMessageReplyMarkup", {"chat_id": chat_id, "message_id": message.get("message_id"),
                                                  "reply_markup": _keyboard(rows)})
        elif kind == "src":
            stored = self._results.get(rest)
            if stored is None or stored["chat_id"] != chat_id:
                self._safe("answerCallbackQuery", {"callback_query_id": query_id, "text": "این پاسخ دیگر در حافظه نیست."})
                return
            self._safe("answerCallbackQuery", {"callback_query_id": query_id})
            blocks = []
            for source in stored["result"].get("sources", [])[:5]:
                where = _location(source)
                excerpt = (source.get("excerpt") or "").strip()
                if len(excerpt) > 700:
                    excerpt = excerpt[:700].rstrip() + " …"
                blocks.append(f"[{source['source_id']}] {source['title']}" + (f" — {where}" if where else "")
                              + f"\n{excerpt}")
            self.send(chat_id, "\n\n— — —\n\n".join(blocks) or "منبعی ثبت نشده است.")
        else:
            self._safe("answerCallbackQuery", {"callback_query_id": query_id})

    # ---------------------------------------------------------------- run loop

    def start(self) -> str | None:
        """Check the token, switch off any webhook and publish the command menu."""
        me = self.api.call("getMe")
        self.bot_username = me.get("username")
        self._safe("deleteWebhook", {"drop_pending_updates": False})
        self._safe("setMyCommands", {"commands": [{"command": c, "description": d} for c, d in COMMANDS]})
        telegram_links.write_heartbeat(self.bot_username, self.db_path)
        return self.bot_username

    def poll_once(self, offset: int | None, timeout: int = 25) -> int | None:
        """One getUpdates round; returns the next offset."""
        params: dict[str, Any] = {"timeout": timeout, "allowed_updates": ["message", "callback_query"]}
        if offset is not None:
            params["offset"] = offset
        updates = self.api.call("getUpdates", params, timeout=timeout + 15)
        for update in updates:
            offset = update["update_id"] + 1
        self.process_updates(updates)
        return offset

    def run_forever(self) -> None:
        name = self.start()
        logger.info("bot @%s is running", name)
        offset: int | None = None
        delay = 1.0
        while not self.stop_event.is_set():
            telegram_links.write_heartbeat(self.bot_username, self.db_path)
            try:
                offset = self.poll_once(offset)
                delay = 1.0
            except TelegramError as exc:
                if exc.code == 401:
                    logger.error("Telegram rejected the token (401); stopping")
                    return
                logger.warning("polling failed: %s (retry in %.0fs)", exc, delay)
                self.stop_event.wait(delay)
                delay = min(delay * 2, 30.0)
        if self._pool:
            self._pool.shutdown(wait=False, cancel_futures=True)


def main() -> int:
    from . import logging_setup

    logging_setup.setup_logging()
    token = bot_token()
    if not token:
        print("TELEGRAM_BOT_TOKEN در .env تنظیم نشده است.\n"
              "۱) در تلگرام به @BotFather پیام بده و /newbot بزن.\n"
              "۲) توکن را در پنل مدیریت (بخش «ربات تلگرام») یا در فایل .env بگذار.", file=sys.stderr)
        return 2
    bot = OrgMindBot(TelegramAPI(token))
    try:
        username = bot.start()
    except TelegramError as exc:
        print(f"اتصال به تلگرام ناموفق بود: {exc}\n"
              "اگر تلگرام بدون VPN باز نمی‌شود، در .env یک پروکسی بگذار: TELEGRAM_PROXY=http://127.0.0.1:10809",
              file=sys.stderr)
        return 1
    print(f"بات @{username} روشن شد. برای توقف Ctrl+C بزن.")
    try:
        bot.run_forever()
    except KeyboardInterrupt:
        bot.stop_event.set()
        print("\nبات متوقف شد.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
