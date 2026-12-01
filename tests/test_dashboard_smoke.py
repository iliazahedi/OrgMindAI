"""Headless UI tests (Streamlit AppTest). Each scenario runs in its own process so the
data directory and login setting can be chosen before orgmind.config is imported."""
import json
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
import os, sys, json
sys.path.insert(0, {root!r})
from streamlit.testing.v1 import AppTest
from orgmind import auth, audit
from orgmind.database import create_organization, insert_document, initialize_database

def new_app():
    at = AppTest.from_file({script!r}, default_timeout=60)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at

def seed(org):
    insert_document(
        {{"id": "d1", "organization_id": org, "title": "آیین‌نامه", "original_filename": "a.txt",
         "stored_path": "a.txt", "file_extension": ".txt", "sha256": "h1", "status": "indexed", "version": 1}},
        [{{"chunk_index": 0, "page_number": 3, "section_label": "ماده 5",
          "content": "هر کارمند در هر سال ۲۴ روز مرخصی استحقاقی دارد.", "extraction_method": "text"}}],
    )
"""


def run_scenario(body, *, login=False):
    with TemporaryDirectory() as tmp:
        env = dict(os.environ, ORGMIND_DATA_DIR=tmp, ORGMIND_ENV_FILE=os.path.join(tmp, ".env"), ORGMIND_PBKDF2_ITERATIONS="1000",
                   ORGMIND_EMBED_MODEL="", PYTHONIOENCODING="utf-8")
        env.pop("ORGMIND_REQUIRE_LOGIN", None)
        if login:
            env["ORGMIND_REQUIRE_LOGIN"] = "1"
        code = PRELUDE.format(root=str(ROOT), script=str(ROOT / "orgmind" / "dashboard.py")) + textwrap.dedent(body)
        proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                              text=True, encoding="utf-8", timeout=180)
        return proc


@unittest.skipUnless(HAVE_STREAMLIT, "streamlit is not installed")
class DashboardSmokeTests(unittest.TestCase):

    def assertScenario(self, proc):
        self.assertEqual(proc.returncode, 0, proc.stdout[-1500:] + proc.stderr[-3000:])

    def test_local_mode_creates_organization_and_shows_tabs(self):
        proc = run_scenario("""
            at = new_app()
            at.sidebar.text_input[0].set_value("سازمان آزمایشی")
            at.sidebar.button[0].click()
            at.run()
            assert not at.exception
            assert [t.label for t in at.tabs] == ["نمای کلی", "پرسش از اسناد", "مدیریت اسناد", "مقایسهٔ نسخه‌ها", "مدیریت و گزارش", "تنظیمات", "وضعیت نسخه"], [t.label for t in at.tabs]
        """)
        self.assertScenario(proc)

    def test_question_flow_shows_answer_sources_warnings_and_persists(self):
        proc = run_scenario("""
            initialize_database()
            org = create_organization("سازمان")
            seed(org)
            import orgmind.llm as llm
            llm.stream_text = lambda instructions, input_text, max_output_tokens=900: iter(["هر کارمند ۲۴ روز ", "مرخصی دارد [S1]. جریمه 99 است."])
            at = new_app()
            at.text_area[0].set_value("مرخصی استحقاقی چند روز است؟")
            [b for b in at.button if "جست" in b.label][0].click()
            at.run()
            assert not at.exception, [e.value for e in at.exception]
            shown = " ".join(str(m.value) for m in at.markdown)
            assert "مرخصی دارد [S1]" in shown, shown
            warns = " ".join(w.value for w in at.warning)
            assert "99" in warns, warns                      # invented number is flagged
            captions = " ".join(c.value for c in at.caption)
            assert "اطمینان بازیابی" in captions, captions
            assert any("[S1]" in e.label for e in at.expander), [e.label for e in at.expander]
            # the result must survive another rerun (e.g. a button click)
            at.run()
            assert any("[S1]" in e.label for e in at.expander)
            events = [e["action"] for e in audit.list_events(10)]
            assert "ask" in events, events
        """)
        self.assertScenario(proc)

    def test_model_failure_still_shows_sources(self):
        proc = run_scenario("""
            initialize_database()
            seed(create_organization("سازمان"))
            import orgmind.llm as llm
            def boom(*a, **k):
                raise RuntimeError("Ollama خاموش است")
                yield
            llm.stream_text = boom
            at = new_app()
            at.text_area[0].set_value("مرخصی استحقاقی چند روز است؟")
            [b for b in at.button if "جست" in b.label][0].click()
            at.run()
            assert not at.exception
            assert any("[S1]" in e.label for e in at.expander)
            assert any("ناموفق" in w.value for w in at.warning), [w.value for w in at.warning]
        """)
        self.assertScenario(proc)

    def test_upload_report_survives_reruns(self):
        # Regression: the old page called st.rerun() right after processing, so the
        # success / error messages and warnings flashed by and were never readable.
        proc = run_scenario("""
            initialize_database()
            create_organization("سازمان")
            at = new_app()
            at.session_state["ingest_report"] = [
                {"name": "book.pdf", "status": "poor_quality", "warnings": ["متن واترمارک تکراری است"]},
                {"name": "ok.pdf", "status": "indexed", "chunks": 12, "partial": False, "warnings": []},
                {"name": "dup.pdf", "status": "duplicate", "warnings": []},
            ]
            at.run()
            for _ in range(2):                                   # still there after another rerun
                assert not at.exception, [e.value for e in at.exception]
                assert any("book.pdf" in e.value for e in at.error)
                assert any("ok.pdf" in e.value for e in at.success)
                assert any("dup.pdf" in e.value for e in at.info)
                assert any("واترمارک" in c.value for c in at.caption)
                at.run()
            [b for b in at.button if b.label == "بستن گزارش"][0].click(); at.run()
            assert not any("book.pdf" in e.value for e in at.error)
        """)
        self.assertScenario(proc)

    def test_login_is_required_and_bootstrap_creates_first_admin(self):
        proc = run_scenario("""
            at = new_app()
            assert [t.label for t in at.text_input][0] == "نام کاربری مدیر", [t.label for t in at.text_input]
            at.text_input[0].set_value("root")
            at.text_input[1].set_value("password123")
            at.text_input[2].set_value("password123")
            at.button[0].click()
            at.run()
            assert not at.exception
            assert auth.has_any_user()
            # now a normal login form is shown
            at = new_app()
            assert "رمز عبور" in [t.label for t in at.text_input]
            at.text_input[0].set_value("root")
            at.text_input[1].set_value("wrong-password")
            at.button[0].click(); at.run()
            assert any("درست نیست" in e.value for e in at.error), [e.value for e in at.error]
            at.text_input[1].set_value("password123")
            at.button[0].click(); at.run()
            assert not at.exception
            assert any("سازمان" in h.value for h in at.sidebar.header)
        """, login=True)
        self.assertScenario(proc)

    def test_viewer_cannot_upload_or_delete_and_sees_only_granted_org(self):
        proc = run_scenario("""
            initialize_database()
            org_a = create_organization("سازمان الف")
            org_b = create_organization("سازمان ب")
            seed(org_a)
            uid = auth.create_user("sara", "password123")
            auth.grant_access(uid, org_a, "viewer")
            at = new_app()
            at.text_input[0].set_value("sara"); at.text_input[1].set_value("password123")
            at.button[0].click(); at.run()
            assert not at.exception, [e.value for e in at.exception]
            options = at.sidebar.selectbox[0].options
            assert options == ["سازمان الف"], options                # org B is invisible
            assert [t.label for t in at.tabs] == ["نمای کلی", "پرسش از اسناد", "مدیریت اسناد", "مقایسهٔ نسخه‌ها", "حساب من", "وضعیت نسخه"]
            assert not [b for b in at.button if b.label in ("پردازش و ثبت اسناد", "حذف سند")]
            assert any("مشاهده‌گر" in i.value for i in at.info)
        """, login=True)
        self.assertScenario(proc)

    def test_daily_limit_blocks_the_web_question_and_shows_usage(self):
        proc = run_scenario("""
            initialize_database()
            org = create_organization("سازمان"); seed(org)
            uid = auth.create_user("sara", "password123")
            auth.grant_access(uid, org, "viewer")
            from orgmind import quota
            quota.set_limits(uid, daily=1, monthly=10)
            import orgmind.llm as llm
            llm.stream_text = lambda instructions, input_text, max_output_tokens=900: iter(["۲۴ روز [S1]"])
            at = new_app()
            at.text_input[0].set_value("sara"); at.text_input[1].set_value("password123")
            at.button[0].click(); at.run()
            assert any("سهمیهٔ امروز" in str(m.value) for m in at.markdown), "usage bar is shown for limited users"
            at.text_area[0].set_value("مرخصی استحقاقی چند روز است؟")
            [b for b in at.button if "جست" in b.label][0].click(); at.run()
            assert not at.exception, [e.value for e in at.exception]
            assert quota.usage("sara")["today"] == 1
            at.text_area[0].set_value("مرخصی استحقاقی چند روز است؟ دوباره")
            [b for b in at.button if "جست" in b.label][0].click(); at.run()
            assert any("سقف پرسش امروز" in e.value for e in at.error), [e.value for e in at.error]
            assert quota.usage("sara")["today"] == 1            # the refused question is not counted or answered
        """, login=True)
        self.assertScenario(proc)

    def test_account_tab_changes_password_and_makes_a_telegram_code(self):
        proc = run_scenario("""
            initialize_database()
            org = create_organization("سازمان"); seed(org)
            uid = auth.create_user("sara", "password123")
            auth.grant_access(uid, org, "viewer")
            os.environ["TELEGRAM_BOT_TOKEN"] = "123456789:" + "A" * 35
            from orgmind import telegram_links
            at = new_app()
            at.text_input[0].set_value("sara"); at.text_input[1].set_value("password123")
            at.button[0].click(); at.run()
            fields = {t.label: t for t in at.text_input}
            fields["رمز فعلی"].set_value("wrong-password")
            fields["رمز جدید (حداقل ۸ نویسه)"].set_value("brand-new-pass")
            fields["تکرار رمز جدید"].set_value("brand-new-pass")
            [b for b in at.button if b.label == "تغییر رمز"][0].click(); at.run()
            assert any("رمز فعلی درست نیست" in e.value for e in at.error), [e.value for e in at.error]
            fields = {t.label: t for t in at.text_input}
            fields["رمز فعلی"].set_value("password123")
            fields["رمز جدید (حداقل ۸ نویسه)"].set_value("brand-new-pass")
            fields["تکرار رمز جدید"].set_value("brand-new-pass")
            [b for b in at.button if b.label == "تغییر رمز"][0].click(); at.run()
            assert any("رمز عبور تغییر کرد" in e.value for e in at.success), [e.value for e in at.success]
            assert auth.authenticate("sara", "brand-new-pass")["username"] == "sara"
            [b for b in at.button if b.label == "ساخت کد اتصال"][0].click(); at.run()
            code = [c.value for c in at.code if c.value.startswith("/start OM-")][0].split()[1]
            assert telegram_links.redeem_link_code(code, 777)["username"] == "sara"
        """, login=True)
        self.assertScenario(proc)

    def test_document_filter_narrows_the_list(self):
        proc = run_scenario("""
            initialize_database()
            org = create_organization("سازمان"); seed(org)
            at = new_app()
            f = [t for t in at.text_input if t.label == "جست‌وجو در عنوان یا نام فایل"][0]
            f.set_value("چیزی که وجود ندارد"); at.run()
            assert any("سندی با این فیلتر پیدا نشد" in i.value for i in at.info), [i.value for i in at.info]
            f = [t for t in at.text_input if t.label == "جست‌وجو در عنوان یا نام فایل"][0]
            f.set_value("آیین"); at.run()
            assert not any("سندی با این فیلتر پیدا نشد" in i.value for i in at.info)
            assert any("نمایش 1 از 1 سند" in c.value for c in at.caption), [c.value for c in at.caption]
        """)
        self.assertScenario(proc)

    def test_admin_can_edit_metadata_and_delete_document(self):
        proc = run_scenario("""
            initialize_database()
            org = create_organization("سازمان"); seed(org)
            auth.create_user("root", "password123", is_admin=True)
            at = new_app()
            at.text_input[0].set_value("root"); at.text_input[1].set_value("password123")
            at.button[0].click(); at.run()
            assert not at.exception, [e.value for e in at.exception]
            # edit: mark as repealed
            sel = [s for s in at.selectbox if s.label == "وضعیت حقوقی"][0]
            sel.set_value("repealed")
            [b for b in at.button if b.label == "ذخیرهٔ تغییرات"][0].click(); at.run()
            assert not at.exception, [e.value for e in at.exception]
            from orgmind.database import list_documents, search_chunks
            assert list_documents(org)[0]["legal_status"] == "repealed"
            assert search_chunks(org, "مرخصی") == []
            # delete requires the confirmation checkbox
            delete = [b for b in at.button if b.label == "حذف سند"][0]
            assert delete.disabled
            [c for c in at.checkbox if "مطمئنم" in c.label][0].check(); at.run()
            [b for b in at.button if b.label == "حذف سند"][0].click(); at.run()
            assert not at.exception
            assert list_documents(org) == []
            actions = [e["action"] for e in audit.list_events(20)]
            assert "edit_document" in actions and "delete_document" in actions, actions
        """, login=True)
        self.assertScenario(proc)


    def test_second_identical_question_is_served_from_cache(self):
        proc = run_scenario("""
            initialize_database()
            seed(create_organization("سازمان"))
            import orgmind.llm as llm
            calls = []
            def fake_stream(instructions, input_text, max_output_tokens=900):
                calls.append(1)
                return iter(["هر کارمند ۲۴ روز مرخصی دارد [S1]."])
            llm.stream_text = fake_stream
            def ask(at, text):
                at.text_area[0].set_value(text)
                [b for b in at.button if "جست" in b.label][0].click()
                at.run()
                assert not at.exception, [e.value for e in at.exception]
            at = new_app()
            ask(at, "مرخصی استحقاقی چند روز است؟")
            assert len(calls) == 1
            assert not any("ذخیره‌شده" in c.value for c in at.caption)
            ask(at, "مرخصی استحقاقی چند روز است")                  # same question, different punctuation
            assert len(calls) == 1, calls                          # the model was NOT called again
            assert any("ذخیره‌شده" in c.value for c in at.caption)
            fresh = [c for c in at.checkbox if "بدون پاسخ ذخیره‌شده" in c.label][0]
            fresh.check()
            ask(at, "مرخصی استحقاقی چند روز است؟")
            assert len(calls) == 2, calls                           # «fresh answer» bypasses the cache
        """)
        self.assertScenario(proc)

    def test_sources_show_highlighted_words_and_escape_document_html(self):
        proc = run_scenario("""
            initialize_database()
            org = create_organization("سازمان")
            from orgmind.database import insert_document as ins
            ins({"id": "x", "organization_id": org, "title": "سند", "original_filename": "a.txt", "stored_path": "a.txt",
                 "file_extension": ".txt", "sha256": "hx", "status": "indexed", "version": 1},
                [{"chunk_index": 0, "page_number": 1, "section_label": "ماده 5",
                  "content": "کارمندان مرخصی دارند <script>alert(1)</script>", "extraction_method": "text"}])
            import orgmind.llm as llm
            llm.stream_text = lambda instructions, input_text, max_output_tokens=900: iter(["بله [S1]"])
            at = new_app()
            at.text_area[0].set_value("کارمند مرخصی")
            [b for b in at.button if "جست" in b.label][0].click(); at.run()
            assert not at.exception, [e.value for e in at.exception]
            html = " ".join(str(m.value) for m in at.markdown)
            assert "<mark>مرخصی</mark>" in html and "<mark>کارمندان</mark>" in html, html
            assert "<script>" not in html and "&lt;script&gt;" in html
        """)
        self.assertScenario(proc)

    def test_compare_tab_shows_changes_between_versions(self):
        proc = run_scenario("""
            initialize_database()
            org = create_organization("سازمان")
            def add(doc_id, version, replaces, text):
                from orgmind.database import insert_document as ins
                ins({"id": doc_id, "organization_id": org, "title": "آیین‌نامه", "original_filename": doc_id + ".txt",
                     "stored_path": doc_id, "file_extension": ".txt", "sha256": doc_id, "status": "indexed",
                     "version": version, "replaces_id": replaces},
                    [{"chunk_index": 0, "page_number": 1, "section_label": "ماده 1", "content": text, "extraction_method": "text"}])
            add("v1", 1, None, "مرخصی بیست روز است")
            add("v2", 2, "v1", "مرخصی بیست و چهار روز است")
            at = new_app()
            assert at.selectbox[1].value == "v1" or True
            old = [s for s in at.selectbox if s.label == "نسخهٔ قدیم"][0]
            new = [s for s in at.selectbox if s.label == "نسخهٔ جدید"][0]
            assert (old.value, new.value) == ("v1", "v2"), (old.value, new.value)    # defaults follow the version chain
            metrics = {m.label: m.value for m in at.metric}
            assert metrics["تغییرکرده"] == "1" and metrics["اضافه‌شده"] == "0", metrics
            html = " ".join(str(m.value) for m in at.markdown)
            assert "<ins>و چهار</ins>" in html, html
        """)
        self.assertScenario(proc)

    def test_facts_table_for_a_document(self):
        proc = run_scenario("""
            initialize_database()
            org = create_organization("سازمان")
            from orgmind.database import insert_document as ins
            ins({"id": "f1", "organization_id": org, "title": "سند", "original_filename": "a.txt", "stored_path": "a.txt",
                 "file_extension": ".txt", "sha256": "hf", "status": "indexed", "version": 1},
                [{"chunk_index": 0, "page_number": 2, "section_label": "ماده 4",
                  "content": "کارمند باید ظرف سه روز کاری گزارش دهد.", "extraction_method": "text"}])
            at = new_app()
            [c for c in at.checkbox if c.label == "نمایش جدول"][0].check(); at.run()
            assert not at.exception, [e.value for e in at.exception]
            rows = at.dataframe[-1].value
            assert "سه روز کاری" in list(rows["عبارت"]), rows
        """)
        self.assertScenario(proc)

    def test_question_rate_limit_is_enforced(self):
        proc = run_scenario("""
            os.environ["ORGMIND_ASK_LIMIT_PER_MINUTE"] = "2"
            initialize_database()
            seed(create_organization("سازمان"))
            import orgmind.llm as llm
            llm.stream_text = lambda instructions, input_text, max_output_tokens=900: iter(["بله [S1]"])
            at = new_app()
            for i in range(3):
                at.text_area[0].set_value(f"مرخصی استحقاقی سؤال شماره {i}")
                [b for b in at.button if "جست" in b.label][0].click(); at.run()
                assert not at.exception, [e.value for e in at.exception]
            assert any("از حد مجاز" in e.value for e in at.error), [e.value for e in at.error]
        """)
        self.assertScenario(proc)

    def test_idle_session_expires(self):
        proc = run_scenario("""
            import time
            os.environ["ORGMIND_SESSION_MINUTES"] = "0.01"        # 0.6 seconds
            initialize_database()
            create_organization("سازمان")
            auth.create_user("root", "password123", is_admin=True)
            at = new_app()
            at.text_input[0].set_value("root"); at.text_input[1].set_value("password123")
            at.button[0].click(); at.run()
            assert not at.exception and any("سازمان" in h.value for h in at.sidebar.header)
            time.sleep(1.2)
            at.run()
            assert not at.exception, [e.value for e in at.exception]
            assert [t.label for t in at.text_input][:2] == ["نام کاربری", "رمز عبور"]     # back at the login form
            assert any("منقضی" in w.value for w in at.warning), [w.value for w in at.warning]
            assert "session_expired" in [e["action"] for e in audit.list_events(10)]
        """, login=True)
        self.assertScenario(proc)

    def test_admin_can_create_and_revoke_api_tokens(self):
        proc = run_scenario("""
            initialize_database()
            create_organization("سازمان")
            auth.create_user("root", "password123", is_admin=True)
            at = new_app()
            at.text_input[0].set_value("root"); at.text_input[1].set_value("password123")
            at.button[0].click(); at.run()
            assert not at.exception, [e.value for e in at.exception]
            name = [t for t in at.text_input if t.label == "نام توکن"][0]
            name.set_value("گزارش هفتگی")
            [b for b in at.button if b.label == "ساخت توکن"][0].click(); at.run()
            assert not at.exception, [e.value for e in at.exception]
            shown = [c.value for c in at.code]
            assert shown and shown[0].startswith("omk_"), shown
            assert auth.authenticate_token(shown[0])["username"] == "root"
            [b for b in at.button if b.label == "ابطال توکن"][0].click(); at.run()
            assert auth.authenticate_token(shown[0]) is None
        """, login=True)
        self.assertScenario(proc)

    def test_health_check_button_reports_without_crashing(self):
        proc = run_scenario("""
            initialize_database()
            create_organization("سازمان")
            at = new_app()
            [b for b in at.button if "بررسی سلامت" in b.label][0].click(); at.run()
            assert not at.exception, [e.value for e in at.exception]
            text = " ".join(str(m.value) for m in at.markdown)
            assert "Ollama" in text and "پایگاه داده" in text, text
        """)
        self.assertScenario(proc)


    def test_empty_installation_shows_onboarding_and_demo_button_builds_everything(self):
        proc = run_scenario("""
            at = new_app()
            texts = " ".join(str(m.value) for m in at.markdown)
            assert "با سه قدم شروع کن" in texts, texts
            assert [t.label for t in at.tabs] == []                       # nothing to manage yet
            [b for b in at.button if b.key == "load_demo_main"][0].click(); at.run()
            assert not at.exception, [e.value for e in at.exception]
            from orgmind.database import list_organizations, list_documents
            orgs = list_organizations()
            assert [o["name"] for o in orgs] == ["سازمان نمونه (نمایشی)"], orgs
            assert len(list_documents(orgs[0]["id"])) == 5
            assert "نمای کلی" in [t.label for t in at.tabs]
            assert "load_demo" in [e["action"] for e in audit.list_events(10)]
            # the sample questions are offered as one-click suggestions
            chips = [b.label for b in at.button if b.label.startswith("💡")]
            assert len(chips) == 6, chips
        """)
        self.assertScenario(proc)

    def test_suggestion_chip_fills_the_question_box(self):
        proc = run_scenario("""
            from orgmind import demo
            demo.load_demo()
            at = new_app()
            chip = [b for b in at.button if b.label.startswith("💡")][0]
            chip.click(); at.run()
            assert not at.exception, [e.value for e in at.exception]
            assert at.text_area[0].value == demo.SUGGESTED_QUESTIONS[0], at.text_area[0].value
        """)
        self.assertScenario(proc)

    def test_every_question_is_logged_and_the_overview_fills_up(self):
        proc = run_scenario("""
            from orgmind import demo, analytics
            org = demo.load_demo()["organization_id"]
            import orgmind.llm as llm
            llm.stream_text = lambda instructions, input_text, max_output_tokens=900: iter(["مرخصی استحقاقی ۲۴ روز است [S1]."])
            at = new_app()
            def ask(text):
                at.text_area[0].set_value(text)
                [b for b in at.button if "جست" in b.label and not b.label.startswith("💡")][0].click(); at.run()
                assert not at.exception, [e.value for e in at.exception]
            ask("مرخصی استحقاقی سالانه کارمندان چند روز است؟")
            ask("نرخ حق ماموریت خارج از کشور چقدر است؟")                 # not in the documents
            s = analytics.summary(org, 30)
            assert (s["total"], s["answered"], s["no_evidence"]) == (2, 1, 1), s
            gaps = analytics.knowledge_gaps(org, 30)
            assert [g["question"] for g in gaps] == ["نرخ حق ماموریت خارج از کشور چقدر است؟"], gaps
            assert analytics.top_documents(org, 30)[0]["title"].startswith("آیین‌نامه استخدامی")
            metrics = {m.label: m.value for m in at.metric}
            assert metrics["تعداد پرسش‌ها"] == "2" and metrics["نرخ پاسخ‌دهی"] == "50%", metrics
            frames = [d.value for d in at.dataframe]
            assert any("نرخ حق ماموریت" in str(f.to_dict()) for f in frames), frames
        """)
        self.assertScenario(proc)

    def test_settings_are_validated_saved_and_applied(self):
        proc = run_scenario("""
            from orgmind import settings
            create_organization("سازمان")
            env_file = os.environ["ORGMIND_ENV_FILE"]
            open(env_file, "w", encoding="utf-8").write("# تنظیمات" + chr(10) + "OLLAMA_BASE_URL=http://127.0.0.1:11434" + chr(10))
            at = new_app()
            ctx = [n for n in at.number_input if n.label.startswith("پنجرهٔ متن مدل")][0]
            ctx.set_value(8192)
            [b for b in at.button if b.label == "ذخیرهٔ تنظیمات"][0].click(); at.run()
            assert not at.exception, [e.value for e in at.exception]
            assert settings.read_env(env_file)["OLLAMA_NUM_CTX"] == "8192"
            assert "# تنظیمات" in open(env_file, encoding="utf-8").read()          # comments kept
            assert "OLLAMA_BASE_URL" in settings.read_env(env_file)
            assert os.environ["OLLAMA_NUM_CTX"] == "8192"                             # applied without restart
            assert any("ذخیره شد" in s.value for s in at.success), [s.value for s in at.success]
            assert "change_settings" in [e["action"] for e in audit.list_events(10)]
            # a restart-only setting says so
            workers = [n for n in at.number_input if n.label.startswith("OCR موازی")][0]
            workers.set_value(3)
            [b for b in at.button if b.label == "ذخیرهٔ تنظیمات"][0].click(); at.run()
            assert any("دوباره اجرا کن" in i.value for i in at.info), [i.value for i in at.info]
        """)
        self.assertScenario(proc)

    def test_viewer_does_not_get_the_settings_or_admin_tabs(self):
        proc = run_scenario("""
            initialize_database()
            org = create_organization("سازمان"); seed(org)
            uid = auth.create_user("sara", "password123"); auth.grant_access(uid, org, "viewer")
            at = new_app()
            at.text_input[0].set_value("sara"); at.text_input[1].set_value("password123")
            at.button[0].click(); at.run()
            labels = [t.label for t in at.tabs]
            assert "تنظیمات" not in labels and "مدیریت و گزارش" not in labels, labels
            assert not [n for n in at.number_input if n.label.startswith("پنجرهٔ متن")]
        """, login=True)
        self.assertScenario(proc)


if __name__ == "__main__":
    unittest.main()
