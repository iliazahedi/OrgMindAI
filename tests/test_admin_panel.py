"""Headless tests of the admin panel (Streamlit AppTest). One process per scenario so the data
directory is chosen before orgmind.config is imported."""
import os
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import streamlit.testing.v1  # noqa: F401
    HAVE_STREAMLIT = True
except Exception:  # pragma: no cover
    HAVE_STREAMLIT = False

ROOT = Path(__file__).resolve().parent.parent

PRELUDE = """
import os, sys
sys.path.insert(0, {root!r})
from streamlit.testing.v1 import AppTest
from orgmind import auth, audit, quota, telegram_links, admin_tools
from orgmind.database import create_organization, initialize_database

def new_app():
    at = AppTest.from_file({script!r}, default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at

def field(elements, label):
    found = [e for e in elements if e.label == label]
    assert found, (label, [e.label for e in elements])
    return found[0]

def press(at, label):
    field(at.button, label).click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]

def login(at, name, password):
    field(at.text_input, "نام کاربری").set_value(name)
    field(at.text_input, "رمز عبور").set_value(password)
    press(at, "ورود")
"""


def run_scenario(body):
    with TemporaryDirectory() as tmp:
        env = dict(os.environ, ORGMIND_DATA_DIR=tmp, ORGMIND_ENV_FILE=os.path.join(tmp, ".env"),
                   ORGMIND_PBKDF2_ITERATIONS="1000", ORGMIND_EMBED_MODEL="", PYTHONIOENCODING="utf-8")
        for name in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_PROXY", "TELEGRAM_API_BASE"):
            env.pop(name, None)
        code = PRELUDE.format(root=str(ROOT), script=str(ROOT / "orgmind" / "admin_panel.py")) + textwrap.dedent(body)
        return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                              encoding="utf-8", timeout=180)


@unittest.skipUnless(HAVE_STREAMLIT, "streamlit is not installed")
class AdminPanelTests(unittest.TestCase):
    def assertScenario(self, proc):
        self.assertEqual(proc.returncode, 0, proc.stdout[-1500:] + proc.stderr[-3000:])

    def test_first_run_creates_the_admin_and_only_admins_get_in(self):
        self.assertScenario(run_scenario("""
            at = new_app()
            assert any("هنوز کاربری وجود ندارد" in i.value for i in at.info)
            field(at.text_input, "نام کاربری مدیر").set_value("boss")
            field(at.text_input, "رمز عبور (حداقل ۸ نویسه)").set_value("password-1")
            field(at.text_input, "تکرار رمز عبور").set_value("password-1")
            press(at, "ساخت مدیر")
            auth.create_user("sara", "password-2")
            login(at, "sara", "password-2")                       # an ordinary user is refused
            assert any("فقط برای مدیر کل" in e.value for e in at.error), [e.value for e in at.error]
            assert not at.tabs
            login(at, "boss", "password-1")
            assert [t.label for t in at.tabs] == ["👥 کاربران", "➕ کاربر جدید", "📊 مصرف", "🤖 ربات تلگرام", "⚙️ پیش‌فرض‌ها"], [t.label for t in at.tabs]
            actions = [e["action"] for e in audit.list_events(20)]
            assert "panel_login" in actions and "panel_denied" in actions, actions
        """))

    def test_create_user_with_limits_then_edit_and_manage(self):
        self.assertScenario(run_scenario("""
            auth.create_user("boss", "password-1", is_admin=True)
            org = create_organization("سازمان من")
            at = new_app()
            login(at, "boss", "password-1")
            field(at.text_input, "نام کاربری").set_value("sara")
            field(at.number_input, "سقف پرسش در روز (۰ = نامحدود)").set_value(5)
            field(at.number_input, "سقف پرسش در ۳۰ روز (۰ = نامحدود)").set_value(50)
            press(at, "ساخت کاربر")
            shown = " ".join(str(c.value) for c in at.code)
            assert "sara" in shown, shown
            password = [c.value for c in at.code if c.value not in ("sara",) and len(c.value) == 12][0]
            user = auth.authenticate("sara", password)             # the shown password really works
            limits = quota.get_limits(user["id"])
            assert (limits["daily"], limits["monthly"]) == (5, 50), limits
            assert auth.list_user_organizations(user)[0]["name"] == "سازمان من"   # the only organization is pre-selected

            # edit: change the limits and cut off Telegram
            at = new_app()
            login(at, "boss", "password-1")
            field(at.selectbox, "کاربر").set_value(user["id"])
            at.run()
            field(at.number_input, "پرسش در روز").set_value(9)
            field(at.number_input, "پرسش در ۳۰ روز").set_value(90)
            field(at.checkbox, "استفادهٔ تلگرام مجاز است").set_value(False)
            press(at, "ذخیرهٔ سقف‌ها")
            limits = quota.get_limits(user["id"])
            assert (limits["daily"], limits["monthly"], limits["telegram_allowed"]) == (9, 90, False), limits
            # impossible limits are refused with a message
            field(at.number_input, "پرسش در روز").set_value(500)
            press(at, "ذخیرهٔ سقف‌ها")
            assert any("سقف روزانه" in e.value for e in at.error), [e.value for e in at.error]

            press(at, "📲 کد اتصال تلگرام")
            code = [c.value for c in at.code if c.value.startswith("OM-")][0]
            assert telegram_links.redeem_link_code(code, 42)["username"] == "sara"
            press(at, "🔑 رمز جدید")
            new_password = [c.value for c in at.code if len(c.value) == 12 and c.value != password][0]
            assert auth.authenticate("sara", new_password)["username"] == "sara"
            press(at, "⛔ غیرفعال کردن")
            assert not auth.get_user(user["id"])["is_active"]
        """))

    def test_cannot_lock_yourself_out_and_defaults_are_saved_in_the_database(self):
        self.assertScenario(run_scenario("""
            boss = auth.create_user("boss", "password-1", is_admin=True)
            at = new_app()
            login(at, "boss", "password-1")
            at.run()
            toggle = field(at.button, "⛔ غیرفعال کردن")
            assert toggle.disabled                                 # not for your own account
            field(at.number_input, "سقف روزانه (۰ = نامحدود)").set_value(7)
            field(at.number_input, "سقف ۳۰ روز (۰ = نامحدود)").set_value(70)
            press(at, "ذخیرهٔ پیش‌فرض‌ها")
            assert quota.default_limits() == {"daily": 7, "monthly": 70}, quota.default_limits()
            # the new-user form starts from those defaults
            at = new_app()
            login(at, "boss", "password-1")
            assert field(at.number_input, "سقف پرسش در روز (۰ = نامحدود)").value == 7
        """))

    def test_bot_settings_validate_the_token_and_never_echo_it(self):
        self.assertScenario(run_scenario("""
            auth.create_user("boss", "password-1", is_admin=True)
            at = new_app()
            login(at, "boss", "password-1")
            field(at.text_input, "توکن ربات").set_value("not-a-token")
            press(at, "ذخیرهٔ تنظیمات ربات")
            assert any("شکل توکن" in e.value for e in at.error), [e.value for e in at.error]
            good = "123456789:" + "A" * 35
            field(at.text_input, "توکن ربات").set_value(good)
            field(at.text_input, "پروکسی HTTP (اختیاری)").set_value("http://127.0.0.1:10809")
            press(at, "ذخیرهٔ تنظیمات ربات")
            text = open(os.environ["ORGMIND_ENV_FILE"], encoding="utf-8").read()
            assert f"TELEGRAM_BOT_TOKEN={good}" in text and "TELEGRAM_PROXY=http://127.0.0.1:10809" in text, text
            assert good not in " ".join(str(e.value) for group in (at.markdown, at.caption, at.success, at.info, at.code) for e in group)
            assert field(at.text_input, "توکن ربات").proto.type == 1        # masked in the browser
            assert "TELEGRAM_API_BASE" not in text, text                       # empty optional settings are not written
            assert all(good not in str(e["detail"]) for e in audit.list_events(20)), "token leaked into the audit log"
        """))


if __name__ == "__main__":
    unittest.main()
