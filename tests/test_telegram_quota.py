"""Usage limits, Telegram linking, the shared ask service and the Telegram bot (with a fake Telegram API)."""
import json
import os
import threading
import unittest
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("ORGMIND_PBKDF2_ITERATIONS", "1000")
os.environ["ORGMIND_EMBED_MODEL"] = ""

from orgmind import analytics, audit, auth, quota, service, telegram_bot, telegram_links  # noqa: E402
from orgmind.database import create_organization, initialize_database, insert_document  # noqa: E402


def seed(db, org, doc_id="d1"):
    insert_document(
        {"id": doc_id, "organization_id": org, "title": "آیین‌نامه", "original_filename": "a.txt",
         "stored_path": "a.txt", "file_extension": ".txt", "sha256": "h" + doc_id, "status": "indexed", "version": 1},
        [{"chunk_index": 0, "page_number": 3, "section_label": "ماده 5",
          "content": "هر کارمند در هر سال ۲۴ روز مرخصی استحقاقی دارد.", "extraction_method": "text"}],
        db_path=db,
    )


class FakeAPI:
    """Records Bot API calls; returns canned results."""

    def __init__(self):
        self.calls = []
        self.files = {}
        self._id = 0

    def call(self, method, params=None, timeout=None):
        self.calls.append((method, params or {}))
        if method == "sendMessage":
            self._id += 1
            return {"message_id": self._id}
        if method == "getFile":
            return {"file_path": "docs/" + params["file_id"]}
        return {}

    def download(self, path):
        return self.files[path]

    def texts(self, chat_id=None):
        return [p["text"] for m, p in self.calls if m == "sendMessage" and (chat_id is None or p["chat_id"] == chat_id)]

    def last(self):
        return self.texts()[-1]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.db = str(Path(self.tmp.name) / "t.db")
        initialize_database(self.db)
        self.org = create_organization("سازمان آزمایشی", self.db)
        seed(self.db, self.org)
        self.admin_id = auth.create_user("boss", "password-1", is_admin=True, db_path=self.db)
        self.sara_id = auth.create_user("sara", "password-2", db_path=self.db)
        auth.grant_access(self.sara_id, self.org, "viewer", self.db)
        self.admin = {"id": self.admin_id, "username": "boss", "is_admin": True}
        self.sara = {"id": self.sara_id, "username": "sara", "is_admin": False}
        self._orig = service.answer_question
        self.calls = []

        def fake(org, question, **kw):
            self.calls.append(question)
            return {"status": "answered", "answer": "۲۴ روز [S1]", "confidence": "high", "warnings": [],
                    "sources": [{"source_id": "S1", "title": "آیین‌نامه", "page_number": 3,
                                 "section_label": "ماده 5", "document_id": "d1", "excerpt": "متن منبع"}]}
        service.answer_question = fake

    def tearDown(self):
        service.answer_question = self._orig
        self.tmp.cleanup()


class AuthGuardTests(Base):
    def test_last_admin_cannot_be_disabled_deleted_or_demoted(self):
        for action in (lambda: auth.set_user_active(self.admin_id, False, self.db),
                       lambda: auth.delete_user(self.admin_id, self.db),
                       lambda: auth.set_user_admin(self.admin_id, False, self.db)):
            with self.assertRaises(auth.AuthError):
                action()
        second = auth.create_user("boss2", "password-3", is_admin=True, db_path=self.db)
        auth.set_user_active(self.admin_id, False, self.db)          # now allowed: another admin remains
        with self.assertRaises(auth.AuthError):
            auth.delete_user(second, self.db)

    def test_delete_user_cleans_related_rows_but_keeps_the_log(self):
        quota.set_limits(self.sara_id, daily=5, db_path=self.db)
        telegram_links.redeem_link_code(telegram_links.create_link_code(self.sara_id, self.db), 111, "s", self.db)
        analytics.log_qa(self.org, "سؤال", {"status": "answered"}, username="sara", db_path=self.db)
        auth.delete_user(self.sara_id, self.db)
        self.assertIsNone(telegram_links.get_link(111, self.db))
        self.assertEqual(quota.get_limits(self.sara_id, self.db)["custom"], False)
        self.assertEqual(len(analytics.recent_questions(self.org, 5, self.db)), 1)

    def test_change_password_needs_the_old_one(self):
        with self.assertRaises(auth.AuthError):
            auth.change_password(self.sara_id, "wrong", "new-password-1", self.db)
        auth.change_password(self.sara_id, "password-2", "new-password-1", self.db)
        self.assertEqual(auth.authenticate("sara", "new-password-1", self.db)["username"], "sara")
        self.assertRegex(auth.generate_password(), r"^[A-Za-z0-9]{12}$")


class QuotaTests(Base):
    def log(self, n, status="answered", username="sara", at=None):
        for _ in range(n):
            analytics.log_qa(self.org, "سؤال", {"status": status}, username=username, db_path=self.db)

    def test_daily_limit_blocks_and_only_delivered_answers_count(self):
        quota.set_limits(self.sara_id, daily=3, monthly=10, db_path=self.db)
        self.log(2)
        self.log(5, status="ai_error")                      # model errors are free
        self.log(5, status="invalid_question")
        self.assertEqual(quota.check(self.sara, db_path=self.db)["left_today"], 1)
        self.log(1, username="api:sara")                    # API questions count for the user
        with self.assertRaises(quota.QuotaError) as caught:
            quota.check(self.sara, db_path=self.db)
        self.assertEqual(caught.exception.code, "daily")

    def test_admin_and_local_user_are_never_limited_and_defaults_apply(self):
        quota.set_limits(self.admin_id, daily=1, db_path=self.db)
        self.log(5, username="boss")
        self.assertTrue(quota.check(self.admin, db_path=self.db)["unlimited"])
        self.assertTrue(quota.check({"id": None, "username": "local", "is_admin": True}, db_path=self.db)["unlimited"])
        os.environ["ORGMIND_DEFAULT_DAILY_LIMIT"] = "2"
        try:
            self.log(2)
            with self.assertRaises(quota.QuotaError):
                quota.check(self.sara, db_path=self.db)     # sara has no row of her own: default limit
        finally:
            del os.environ["ORGMIND_DEFAULT_DAILY_LIMIT"]

    def test_expiry_channels_and_validation(self):
        yesterday = (quota.local_now() - timedelta(days=1)).date().isoformat()
        quota.set_limits(self.sara_id, expires_at=yesterday, db_path=self.db)
        with self.assertRaises(quota.QuotaError) as caught:
            quota.check(self.sara, db_path=self.db)
        self.assertEqual(caught.exception.code, "expired")
        quota.set_limits(self.sara_id, telegram_allowed=False, db_path=self.db)
        quota.check(self.sara, "web", self.db)
        with self.assertRaises(quota.QuotaError):
            quota.check(self.sara, "telegram", self.db)
        for bad in ({"daily": -1}, {"daily": 10, "monthly": 5}, {"expires_at": "31/12/2026"}):
            with self.assertRaises(ValueError):
                quota.set_limits(self.sara_id, db_path=self.db, **bad)

    def test_day_starts_at_local_midnight(self):
        os.environ["ORGMIND_TZ_OFFSET_MINUTES"] = "210"
        try:
            noon_utc = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)      # 15:30 in Tehran
            self.assertEqual(quota.day_start_utc(noon_utc), datetime(2026, 11, 19, 20, 30, tzinfo=timezone.utc))
            late_utc = datetime(2026, 11, 20, 21, 0, tzinfo=timezone.utc)      # 00:30 next day in Tehran
            self.assertEqual(quota.day_start_utc(late_utc), datetime(2026, 11, 20, 20, 30, tzinfo=timezone.utc))
        finally:
            del os.environ["ORGMIND_TZ_OFFSET_MINUTES"]

    def test_usage_by_user_and_daily_counts(self):
        self.log(2)
        self.log(1, username="api:sara")
        self.log(1, username="boss")
        data = quota.usage_by_user(30, self.db)
        self.assertEqual(data["sara"]["today"], 3)
        self.assertEqual(data["boss"]["month"], 1)
        days = quota.daily_counts_all(3, self.db)
        self.assertEqual(len(days), 3)
        self.assertEqual(sum(d["web"] for d in days), 4)


class ServiceTests(Base):
    def test_ask_runs_checks_logs_and_caches(self):
        quota.set_limits(self.sara_id, daily=2, db_path=self.db)
        first = service.ask(self.sara, self.org, "مرخصی چند روز است؟", channel="telegram", db_path=self.db)
        again = service.ask(self.sara, self.org, "مرخصی چند روز است", channel="telegram", db_path=self.db)
        self.assertFalse(first["cached"])
        self.assertTrue(again["cached"])
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(again["quota"]["used_today"], 2)
        with self.assertRaises(service.AskDenied) as caught:
            service.ask(self.sara, self.org, "سؤال دیگر", channel="telegram", db_path=self.db)
        self.assertEqual(caught.exception.code, "daily")
        rows = analytics.recent_questions(self.org, 10, self.db)
        self.assertEqual({r["username"] for r in rows}, {"sara"})

    def test_disabled_user_other_org_and_rate_limit(self):
        other = create_organization("دیگر", self.db)
        with self.assertRaises(service.AskDenied) as caught:
            service.ask(self.sara, other, "سؤال طولانی", db_path=self.db)
        self.assertEqual(caught.exception.code, "forbidden")
        service.ask(self.sara, self.org, "سؤال یک", rate_limit=2, use_cache=False, db_path=self.db)
        service.ask(self.sara, self.org, "سؤال دو", rate_limit=2, use_cache=False, db_path=self.db)
        with self.assertRaises(service.AskDenied) as caught:
            service.ask(self.sara, self.org, "سؤال سه", rate_limit=2, use_cache=False, db_path=self.db)
        self.assertEqual(caught.exception.code, "rate")
        auth.set_user_active(self.sara_id, False, self.db)          # disabled while the session is still open
        with self.assertRaises(service.AskDenied) as caught:
            service.ask(self.sara, self.org, "سؤال چهار", rate_limit=0, db_path=self.db)
        self.assertEqual(caught.exception.code, "inactive")


class LinkTests(Base):
    def test_code_is_single_use_expires_and_replaces_old_links(self):
        code = telegram_links.create_link_code(self.sara_id, self.db)
        self.assertTrue(code.startswith("OM-"))
        user = telegram_links.redeem_link_code(code.lower().replace("-", " "), 555, "sara_tg", self.db)
        self.assertEqual(user["username"], "sara")
        with self.assertRaises(telegram_links.LinkError):
            telegram_links.redeem_link_code(code, 556, None, self.db)         # used
        with self.assertRaises(telegram_links.LinkError):
            telegram_links.redeem_link_code("OM-AAAAAAAA", 556, None, self.db)
        telegram_links.redeem_link_code(telegram_links.create_link_code(self.sara_id, self.db), 777, None, self.db)
        self.assertIsNone(telegram_links.get_link(555, self.db))               # one Telegram account per user
        self.assertEqual(telegram_links.get_link(777, self.db)["user"]["username"], "sara")
        expired = telegram_links.create_link_code(self.sara_id, self.db, ttl_minutes=-1)
        with self.assertRaises(telegram_links.LinkError):
            telegram_links.redeem_link_code(expired, 888, None, self.db)

    def test_disabled_user_loses_the_link_and_codes_are_hashed(self):
        code = telegram_links.create_link_code(self.sara_id, self.db)
        telegram_links.redeem_link_code(code, 555, None, self.db)
        auth.set_user_active(self.sara_id, False, self.db)
        self.assertIsNone(telegram_links.get_link(555, self.db))
        with self.assertRaises(telegram_links.LinkError):
            telegram_links.create_link_code(self.sara_id, self.db)
        raw = telegram_links.normalize_code(code)
        from orgmind.database import database_connection
        with database_connection(self.db) as connection:
            stored = [r[0] for r in connection.execute("SELECT code_hash FROM link_codes")]
        self.assertNotIn(raw, " ".join(stored))

    def test_heartbeat(self):
        self.assertFalse(telegram_links.bot_status(self.db)["running"])
        telegram_links.write_heartbeat("my_bot", self.db)
        status = telegram_links.bot_status(self.db)
        self.assertTrue(status["running"])
        self.assertEqual(status["username"], "my_bot")


class BotTests(Base):
    def setUp(self):
        super().setUp()
        self.api = FakeAPI()
        self.bot = telegram_bot.OrgMindBot(self.api, db_path=self.db, workers=0)

    def say(self, chat_id, text, **extra):
        self.bot.handle_update({"update_id": 1, "message": {
            "chat": {"id": chat_id, "type": "private"}, "from": {"username": "tg"}, "text": text, **extra}})

    def press(self, chat_id, data, message_id=9):
        self.bot.handle_update({"update_id": 2, "callback_query": {
            "id": "cb", "data": data, "message": {"chat": {"id": chat_id}, "message_id": message_id}}})

    def link(self, chat_id, user_id):
        self.say(chat_id, "/start " + telegram_links.create_link_code(user_id, self.db))

    def test_unlinked_chat_gets_instructions_and_bad_codes_are_throttled(self):
        self.say(1, "مرخصی چند روز است؟")
        self.assertIn("/start OM-", self.api.last())
        self.assertEqual(self.calls, [])
        for _ in range(telegram_bot.LINK_FAILURES_BEFORE_BLOCK):
            self.say(1, "/start OM-WRONGCODE")
        self.say(1, "/start " + telegram_links.create_link_code(self.sara_id, self.db))
        self.assertIn("ده دقیقه", self.api.last())                         # even a good code is refused while blocked
        self.assertIsNone(telegram_links.get_link(1, self.db))

    def test_link_then_ask_with_sources_feedback_and_quota(self):
        quota.set_limits(self.sara_id, daily=2, db_path=self.db)
        self.link(10, self.sara_id)
        self.assertIn("وصل شد", self.api.texts(10)[0])
        self.say(10, "مرخصی چند روز است؟")
        answer = self.api.last()
        self.assertIn("۲۴ روز", answer)
        self.assertIn("آیین‌نامه — صفحه 3 — ماده 5", answer)
        keyboard = [p for m, p in self.api.calls if m == "sendMessage"][-1]["reply_markup"]["inline_keyboard"]
        buttons = [b["callback_data"] for row in keyboard for b in row]
        self.assertTrue(any(b.startswith("fb:1:") for b in buttons))
        self.press(10, next(b for b in buttons if b.startswith("fb:-1:")))
        from orgmind.database import database_connection
        with database_connection(self.db) as connection:
            self.assertEqual(connection.execute("SELECT rating, username FROM feedback").fetchone()[:], (-1, "sara"))
        self.press(10, next(b for b in buttons if b.startswith("src:")))
        self.assertIn("متن منبع", self.api.last())
        self.say(10, "مرخصی چند روز است")                                  # cached, still counts
        self.say(10, "یک سؤال دیگر درباره حقوق")
        self.assertIn("سقف پرسش امروز", self.api.last())
        self.say(10, "/me")
        self.assertIn("امروز 2 از 2", self.api.last())

    def test_buttons_of_another_chat_and_of_unlinked_chats_are_refused(self):
        self.link(10, self.sara_id)
        self.say(10, "مرخصی چند روز است؟")
        token = next(iter(self.bot._results))
        self.link(11, self.admin_id)
        before = len(self.api.calls)
        self.press(11, f"src:{token}")
        self.assertIn("دیگر در حافظه نیست", json.dumps(self.api.calls[before:], ensure_ascii=False))
        self.press(99, f"src:{token}")
        self.assertIn("حساب وصل نیست", json.dumps(self.api.calls[-1], ensure_ascii=False))

    def test_organization_picker_and_follow_up_history(self):
        other = create_organization("سازمان دوم", self.db)
        auth.grant_access(self.sara_id, other, "viewer", self.db)
        self.link(10, self.sara_id)
        self.assertIn("با کدام سازمان", self.api.last())                   # two organizations: asks first
        self.say(10, "مرخصی چند روز است؟")
        self.assertEqual(self.calls, [])
        self.press(10, f"org:{self.org}")
        self.say(10, "مرخصی چند روز است؟")
        self.assertEqual(len(self.calls), 1)
        self.press(10, "org:not-mine")
        self.assertEqual(telegram_links.get_link(10, self.db)["active_org_id"], self.org)

    def test_admin_commands(self):
        self.link(1, self.admin_id)
        self.link(2, self.sara_id)
        self.say(2, "/users")
        self.assertIn("فقط برای مدیر", self.api.last())
        self.say(1, "/adduser ali 5 50")
        message = self.api.last()
        self.assertIn("نام کاربری: ali", message)
        password = message.split("رمز وب: ")[1].split("\n")[0]
        self.assertEqual(auth.authenticate("ali", password, self.db)["username"], "ali")
        self.assertEqual(quota.get_limits(auth.find_user("ali", self.db)["id"], self.db)["daily"], 5)
        self.assertIn("OM-", message)
        self.say(1, "/adduser ali")
        self.assertIn("قبلاً ثبت", self.api.last())
        self.say(1, "/adduser x abc")
        self.assertIn("شکل درست", self.api.last())
        self.say(1, "/limit sara 7 70")
        self.assertEqual(quota.get_limits(self.sara_id, self.db)["monthly"], 70)
        self.say(1, "/limit sara 100 50")
        self.assertIn("سقف روزانه", self.api.last())
        self.say(1, "/disable sara")
        self.assertIsNone(telegram_links.get_link(2, self.db))
        self.say(2, "مرخصی چند روز است؟")
        self.assertIn("/start OM-", self.api.last())
        self.say(1, "/disable boss")
        self.assertIn("خودت", self.api.last())
        self.say(1, "/enable sara")
        self.say(1, "/code sara")
        self.assertIn("OM-", self.api.last())
        self.say(1, "/users")
        self.assertIn("sara", self.api.last())
        self.say(1, "/stats")
        self.assertIn("پرسش‌های امروز", self.api.last())

    def test_viewer_cannot_upload_editor_can(self):
        self.link(10, self.sara_id)
        self.say(10, "", document={"file_id": "f1", "file_name": "rules.txt", "file_size": 100})
        self.assertIn("ویرایشگر", self.api.last())
        auth.grant_access(self.sara_id, self.org, "editor", self.db)
        self.api.files["docs/f1"] = ("ماده ۱ - هر کارمند ۱۰ روز مرخصی دارد. " * 20).encode("utf-8")
        self.say(10, "", document={"file_id": "f1", "file_name": "rules.txt", "file_size": 100})
        self.assertIn("ثبت شد", self.api.last())
        self.say(10, "", document={"file_id": "f2", "file_name": "virus.exe", "file_size": 10})
        self.assertIn("پشتیبانی نمی‌شود", self.api.last())
        self.say(10, "", document={"file_id": "f3", "file_name": "big.pdf", "file_size": 50 * 1024 * 1024})
        self.assertIn("۲۰ مگابایت", self.api.last())

    def test_groups_are_ignored_and_logout_unlinks(self):
        self.link(10, self.sara_id)
        before = len(self.api.calls)
        self.bot.handle_update({"update_id": 3, "message": {"chat": {"id": -5, "type": "group"}, "text": "/me"}})
        self.assertEqual(len(self.api.calls), before)
        self.say(10, "/logout")
        self.assertIsNone(telegram_links.get_link(10, self.db))

    def test_split_message_and_format_result(self):
        text = ("سطر " * 50 + "\n") * 120
        pieces = telegram_bot.split_message(text, 1000)
        self.assertTrue(all(len(p) <= 1000 for p in pieces) and len(pieces) > 5)
        self.assertEqual(telegram_bot.split_message("   "), ["…"])
        shown = telegram_bot.format_result({"status": "no_evidence", "answer": "پیدا نشد"})
        self.assertTrue(shown.startswith("⚠️"))

    def test_polling_loop_offsets_and_token_rejection(self):
        api = FakeAPI()
        batches = [[{"update_id": 5, "message": {"chat": {"id": 1, "type": "private"}, "text": "/help"}}]]
        original = api.call

        def call(method, params=None, timeout=None):
            if method == "getUpdates":
                api.calls.append((method, params))
                if batches:
                    return batches.pop(0)
                raise telegram_bot.TelegramError("unauthorized", 401)
            if method == "getMe":
                return {"username": "orgmind_test_bot"}
            return original(method, params, timeout)
        api.call = call
        bot = telegram_bot.OrgMindBot(api, db_path=self.db, workers=0)
        bot.run_forever()                                                  # stops on the 401
        offsets = [p.get("offset") for m, p in api.calls if m == "getUpdates"]
        self.assertEqual(offsets, [None, 6])
        self.assertTrue(telegram_links.bot_status(self.db)["running"])
        self.assertEqual(telegram_links.bot_status(self.db)["username"], "orgmind_test_bot")


class TelegramHttpClientTests(unittest.TestCase):
    """The urllib client against a local fake of api.telegram.org (no real network)."""

    def test_calls_errors_and_token_is_not_leaked(self):
        token = "123456789:" + "A" * 35

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.endswith("/getMe"):
                    payload, code = {"ok": True, "result": {"username": "t_bot", "echo": body}}, 200
                else:
                    payload, code = {"ok": False, "error_code": 403, "description": "Forbidden: bot was blocked"}, 403
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            api = telegram_bot.TelegramAPI(token, base=f"http://127.0.0.1:{server.server_port}", proxy="")
            self.assertEqual(api.call("getMe", {"x": "فارسی"})["echo"], {"x": "فارسی"})
            with self.assertRaises(telegram_bot.TelegramError) as caught:
                api.call("sendMessage", {})
            self.assertEqual(caught.exception.code, 403)
            self.assertIn("blocked", str(caught.exception))
        finally:
            server.shutdown()
        dead = telegram_bot.TelegramAPI(token, base="http://127.0.0.1:9", proxy="", timeout=2)
        with self.assertRaises(telegram_bot.TelegramError) as caught:
            dead.call("getMe")
        self.assertNotIn(token, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
