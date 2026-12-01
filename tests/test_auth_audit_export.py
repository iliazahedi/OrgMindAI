import os
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from docx import Document

from orgmind import audit, auth
from orgmind.database import create_organization, initialize_database
from orgmind.export import answer_to_docx, answer_to_markdown


class AuthTests(unittest.TestCase):

    def setUp(self):
        self._env = patch.dict(os.environ, {"ORGMIND_PBKDF2_ITERATIONS": "1000"})
        self._env.start()
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        initialize_database(self.db)
        self.org = create_organization("سازمان یک", db_path=self.db)
        self.org2 = create_organization("سازمان دو", db_path=self.db)

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def test_password_hash_is_salted_and_verifiable(self):
        a, b = auth.hash_password("رمز-خیلی-طولانی-۱"), auth.hash_password("رمز-خیلی-طولانی-۱")
        self.assertNotEqual(a, b)
        self.assertTrue(auth.verify_password("رمز-خیلی-طولانی-۱", a))
        self.assertFalse(auth.verify_password("اشتباه", a))
        self.assertFalse(auth.verify_password("x", "garbage"))

    def test_credentials_are_validated(self):
        with self.assertRaises(auth.AuthError):
            auth.create_user("ab", "password123", db_path=self.db)
        with self.assertRaises(auth.AuthError):
            auth.create_user("valid.user", "short", db_path=self.db)
        auth.create_user("valid.user", "password123", db_path=self.db)
        with self.assertRaises(auth.AuthError):
            auth.create_user("VALID.user", "password123", db_path=self.db)   # case-insensitive duplicate

    def test_login_success_and_failure(self):
        auth.create_user("sara", "password123", db_path=self.db)
        user = auth.authenticate("sara", "password123", self.db)
        self.assertEqual(user["username"], "sara")
        self.assertFalse(user["is_admin"])
        with self.assertRaises(auth.AuthError):
            auth.authenticate("sara", "wrong-password", self.db)
        with self.assertRaises(auth.AuthError):
            auth.authenticate("nobody", "password123", self.db)

    def test_account_locks_after_repeated_failures(self):
        auth.create_user("ali", "password123", db_path=self.db)
        for _ in range(auth.MAX_FAILED_ATTEMPTS):
            with self.assertRaises(auth.AuthError):
                auth.authenticate("ali", "bad-password", self.db)
        with self.assertRaises(auth.AuthError) as ctx:
            auth.authenticate("ali", "password123", self.db)   # even the right password
        self.assertIn("قفل", str(ctx.exception))

    def test_successful_login_resets_failure_counter(self):
        auth.create_user("neda", "password123", db_path=self.db)
        for _ in range(auth.MAX_FAILED_ATTEMPTS - 1):
            with self.assertRaises(auth.AuthError):
                auth.authenticate("neda", "bad-password", self.db)
        auth.authenticate("neda", "password123", self.db)
        with self.assertRaises(auth.AuthError):
            auth.authenticate("neda", "bad-password", self.db)
        auth.authenticate("neda", "password123", self.db)   # not locked

    def test_disabled_user_cannot_log_in(self):
        uid = auth.create_user("old", "password123", db_path=self.db)
        auth.set_user_active(uid, False, self.db)
        with self.assertRaises(auth.AuthError):
            auth.authenticate("old", "password123", self.db)

    def test_roles_and_organization_isolation(self):
        uid = auth.create_user("sara", "password123", db_path=self.db)
        user = auth.authenticate("sara", "password123", self.db)
        self.assertEqual(auth.list_user_organizations(user, self.db), [])
        auth.grant_access(uid, self.org, "viewer", self.db)
        self.assertTrue(auth.has_role(user, self.org, "viewer", self.db))
        self.assertFalse(auth.has_role(user, self.org, "editor", self.db))
        self.assertFalse(auth.has_role(user, self.org2, "viewer", self.db))   # other org: no access
        auth.grant_access(uid, self.org, "editor", self.db)                    # upgrade in place
        self.assertTrue(auth.has_role(user, self.org, "editor", self.db))
        self.assertFalse(auth.has_role(user, self.org, "admin", self.db))
        self.assertEqual([o["name"] for o in auth.list_user_organizations(user, self.db)], ["سازمان یک"])
        auth.revoke_access(uid, self.org, self.db)
        self.assertIsNone(auth.role_for(user, self.org, self.db))

    def test_global_admin_sees_every_organization(self):
        auth.create_user("root", "password123", is_admin=True, db_path=self.db)
        root = auth.authenticate("root", "password123", self.db)
        self.assertEqual(len(auth.list_user_organizations(root, self.db)), 2)
        self.assertTrue(auth.has_role(root, self.org2, "admin", self.db))

    def test_invalid_role_is_refused(self):
        uid = auth.create_user("x.user", "password123", db_path=self.db)
        with self.assertRaises(auth.AuthError):
            auth.grant_access(uid, self.org, "superuser", self.db)

    def test_login_flag_comes_from_environment(self):
        with patch.dict(os.environ, {"ORGMIND_REQUIRE_LOGIN": "1"}):
            self.assertTrue(auth.is_login_required())
        with patch.dict(os.environ, {"ORGMIND_REQUIRE_LOGIN": ""}):
            self.assertFalse(auth.is_login_required())

    def test_has_any_user_and_password_change(self):
        self.assertFalse(auth.has_any_user(self.db))
        uid = auth.create_user("sara", "password123", db_path=self.db)
        self.assertTrue(auth.has_any_user(self.db))
        auth.set_password(uid, "another-pass-456", self.db)
        auth.authenticate("sara", "another-pass-456", self.db)
        with self.assertRaises(auth.AuthError):
            auth.authenticate("sara", "password123", self.db)


class ApiTokenTests(unittest.TestCase):

    def setUp(self):
        self._env = patch.dict(os.environ, {"ORGMIND_PBKDF2_ITERATIONS": "1000"})
        self._env.start()
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        initialize_database(self.db)
        self.uid = auth.create_user("sara", "password123", db_path=self.db)

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()

    def test_token_authenticates_its_owner(self):
        token = auth.create_api_token(self.uid, "گزارش", self.db)
        self.assertTrue(token.startswith("omk_") and len(token) > 40)
        user = auth.authenticate_token(token, self.db)
        self.assertEqual((user["username"], user["is_admin"]), ("sara", False))

    def test_only_a_hash_is_stored(self):
        import sqlite3
        token = auth.create_api_token(self.uid, "گزارش", self.db)
        con = sqlite3.connect(self.db)
        stored = con.execute("SELECT token_hash FROM api_tokens").fetchone()[0]
        con.close()
        self.assertNotIn(token, stored)
        self.assertEqual(len(stored), 64)

    def test_tokens_are_unique(self):
        a = auth.create_api_token(self.uid, "یک", self.db)
        b = auth.create_api_token(self.uid, "دو", self.db)
        self.assertNotEqual(a, b)

    def test_unknown_malformed_and_empty_tokens_are_rejected(self):
        auth.create_api_token(self.uid, "گزارش", self.db)
        for bad in ("", None, "omk_nope", "plain-text", "omk_"):
            self.assertIsNone(auth.authenticate_token(bad, self.db))

    def test_revoked_token_stops_working(self):
        token = auth.create_api_token(self.uid, "گزارش", self.db)
        token_id = auth.list_api_tokens(self.uid, self.db)[0]["id"]
        self.assertTrue(auth.revoke_api_token(token_id, self.db))
        self.assertIsNone(auth.authenticate_token(token, self.db))
        self.assertFalse(auth.revoke_api_token("missing", self.db))

    def test_disabled_user_loses_api_access(self):
        token = auth.create_api_token(self.uid, "گزارش", self.db)
        auth.set_user_active(self.uid, False, self.db)
        self.assertIsNone(auth.authenticate_token(token, self.db))

    def test_last_use_is_recorded(self):
        token = auth.create_api_token(self.uid, "گزارش", self.db)
        self.assertIsNone(auth.list_api_tokens(self.uid, self.db)[0]["last_used_at"])
        auth.authenticate_token(token, self.db)
        self.assertIsNotNone(auth.list_api_tokens(self.uid, self.db)[0]["last_used_at"])

    def test_name_and_user_are_required(self):
        with self.assertRaises(auth.AuthError):
            auth.create_api_token(self.uid, "  ", self.db)
        with self.assertRaises(auth.AuthError):
            auth.create_api_token("no-such-user", "x", self.db)


class AuditAndFeedbackTests(unittest.TestCase):

    def setUp(self):
        self._tmp = TemporaryDirectory()
        self.db = Path(self._tmp.name) / "t.db"
        initialize_database(self.db)
        self.org = create_organization("سازمان", db_path=self.db)

    def tearDown(self):
        self._tmp.cleanup()

    def test_events_are_logged_newest_first_and_scoped(self):
        audit.log_event("ask", username="sara", organization_id=self.org, detail="سؤال اول", db_path=self.db)
        audit.log_event("upload", username="ali", organization_id=self.org, detail="a.pdf", db_path=self.db)
        audit.log_event("login", username="ali", db_path=self.db)
        events = audit.list_events(10, organization_id=self.org, db_path=self.db)
        self.assertEqual([e["action"] for e in events], ["upload", "ask"])
        self.assertEqual(len(audit.list_events(10, db_path=self.db)), 3)

    def test_long_details_are_truncated(self):
        audit.log_event("ask", detail="x" * 5000, db_path=self.db)
        self.assertEqual(len(audit.list_events(1, db_path=self.db)[0]["detail"]), audit.MAX_DETAIL_CHARS)

    def test_logging_never_raises(self):
        audit.log_event("ask", db_path=Path(self._tmp.name) / "no" / "such" / "dir" / "x.db")  # parent is created
        audit.log_event("ask", db_path="/proc/definitely/not/writable.db")                       # must not raise

    def test_feedback_counts_and_bad_questions(self):
        audit.save_feedback(self.org, "سؤال خوب", "پاسخ", 1, db_path=self.db)
        audit.save_feedback(self.org, "سؤال بد", "پاسخ", -1, db_path=self.db)
        audit.save_feedback(self.org, "سؤال بد", "پاسخ دیگر", -1, username="sara", source_ids=["S1"], db_path=self.db)
        self.assertEqual(audit.feedback_stats(self.org, self.db), {"good": 1, "bad": 2})
        self.assertEqual(audit.bad_feedback_questions(self.org, self.db), ["سؤال بد"])
        with self.assertRaises(ValueError):
            audit.save_feedback(self.org, "q", "a", 5, db_path=self.db)


class ExportTests(unittest.TestCase):

    RESULT = {
        "answer": "هر کارمند ۲۴ روز مرخصی دارد [S1].",
        "confidence": "high",
        "warnings": ["یک هشدار نمونه"],
        "sources": [{"source_id": "S1", "title": "آیین‌نامه", "page_number": 3,
                     "section_label": "ماده 5", "excerpt": "متن ماده پنج"}],
    }

    def test_markdown_contains_answer_sources_and_warning(self):
        md = answer_to_markdown("مرخصی چند روز است؟", self.RESULT, "دانشگاه")
        for part in ("مرخصی چند روز است؟", "۲۴ روز", "[S1] آیین‌نامه — صفحه 3 — ماده 5", "یک هشدار نمونه", "دانشگاه"):
            self.assertIn(part, md)

    def test_docx_is_valid_rtl_and_contains_the_text(self):
        data = answer_to_docx("مرخصی چند روز است؟", self.RESULT, "دانشگاه")
        document = Document(BytesIO(data))
        text = "\n".join(p.text for p in document.paragraphs)
        for part in ("مرخصی چند روز است؟", "۲۴ روز", "آیین‌نامه", "ماده 5", "متن ماده پنج"):
            self.assertIn(part, text)
        xml = document.element.xml
        self.assertIn("w:bidi", xml)
        self.assertIn("w:rtl", xml)


if __name__ == "__main__":
    unittest.main()
