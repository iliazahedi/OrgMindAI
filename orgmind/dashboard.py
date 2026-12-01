from __future__ import annotations

import html
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import streamlit as st

# Allow `streamlit run orgmind/dashboard.py` from any working directory.
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from orgmind import analytics, audit, auth, backup, cache, demo, health, logging_setup, quota, service, settings  # noqa: E402
from orgmind import telegram_bot, telegram_links, ui_theme  # noqa: E402
from orgmind import __version__  # noqa: E402
from orgmind.answerer import (  # noqa: E402
    failed_answer,
    finalize_answer,
    is_follow_up,
    prepare_answer,
    stream_answer,
)
from orgmind.compare import compare_documents, comparison_to_markdown, diff_to_html  # noqa: E402
from orgmind.config import DATA_DIR, SUPPORTED_EXTENSIONS  # noqa: E402
from orgmind.database import (  # noqa: E402
    LEGAL_STATUSES,
    create_organization,
    delete_document,
    find_similar_documents,
    get_document_chunks,
    get_version_chain,
    initialize_database,
    list_documents,
    list_organizations,
    update_document_metadata,
)
from orgmind.export import answer_to_docx, answer_to_markdown  # noqa: E402
from orgmind.facts import KIND_LABELS, MODALITY_LABELS, extract_document_facts, facts_to_csv  # noqa: E402
from orgmind.highlight import highlight_html  # noqa: E402
from orgmind.ingest import ingest_file  # noqa: E402
from orgmind.llm import get_configuration_report, is_ai_configured  # noqa: E402

ENV_PATH = Path(os.getenv("ORGMIND_ENV_FILE") or Path(_ROOT) / ".env")
LOCAL_USER = {"id": None, "username": "local", "is_admin": True}
SESSION_MINUTES = float(os.getenv("ORGMIND_SESSION_MINUTES", "480"))   # idle logout; 0 = never
ASK_LIMIT_PER_MINUTE = int(os.getenv("ORGMIND_ASK_LIMIT_PER_MINUTE", "30"))  # 0 = unlimited
LEGAL_LABELS = {
    "active": "معتبر",
    "draft": "پیش‌نویس",
    "superseded": "جایگزین‌شده",
    "repealed": "ابطال‌شده",
}
EXTRACTION_LABELS = {"indexed": "کامل", "partial": "ناقص"}
CONFIDENCE_BADGES = {
    "high": "🟢 اطمینان بازیابی: زیاد",
    "medium": "🟡 اطمینان بازیابی: متوسط",
    "low": "🔴 اطمینان بازیابی: کم",
}


# ==================================================
# 1. PAGE SETUP
# ==================================================

st.set_page_config(page_title="OrgMind AI", page_icon="🧠", layout="wide")

# Persian is right-to-left; code blocks stay left-to-right (shared with the admin panel).
st.markdown(ui_theme.CSS, unsafe_allow_html=True)

initialize_database()
logger = logging_setup.setup_logging()


# ==================================================
# 2. LOGIN (optional: ORGMIND_REQUIRE_LOGIN=1)
# ==================================================

def login_gate() -> dict:
    """Return the signed-in user; show the login form and stop the page otherwise."""
    if not auth.is_login_required():
        return LOCAL_USER
    user = st.session_state.get("user")
    if user:
        now = time.time()
        idle = now - st.session_state.get("last_seen", now)
        if SESSION_MINUTES > 0 and idle > SESSION_MINUTES * 60:
            audit.log_event("session_expired", username=user["username"])
            st.session_state.clear()
            st.session_state["session_notice"] = "نشست به‌دلیل بی‌فعالیتی منقضی شد؛ دوباره وارد شو."
            st.rerun()
        st.session_state["last_seen"] = now
        return user
    if st.session_state.get("session_notice"):
        st.warning(st.session_state.pop("session_notice"))

    st.title("🧠 OrgMind AI")
    if not auth.has_any_user():
        st.info("هنوز کاربری وجود ندارد. اولین کاربر، مدیر کل سامانه خواهد بود.")
        with st.form("bootstrap_form"):
            username = st.text_input("نام کاربری مدیر")
            password = st.text_input("رمز عبور (حداقل ۸ نویسه)", type="password")
            confirm = st.text_input("تکرار رمز عبور", type="password")
            if st.form_submit_button("ساخت مدیر"):
                try:
                    if password != confirm:
                        raise auth.AuthError("دو رمز عبور یکسان نیستند.")
                    auth.create_user(username, password, is_admin=True)
                    audit.log_event("bootstrap_admin", username=username)
                    st.success("مدیر ساخته شد؛ حالا وارد شو.")
                    st.rerun()
                except auth.AuthError as exc:
                    st.error(str(exc))
    else:
        with st.form("login_form"):
            username = st.text_input("نام کاربری")
            password = st.text_input("رمز عبور", type="password")
            if st.form_submit_button("ورود", type="primary"):
                try:
                    st.session_state["user"] = auth.authenticate(username, password)
                    st.session_state["last_seen"] = time.time()
                    audit.log_event("login", username=username)
                    st.rerun()
                except auth.AuthError as exc:
                    audit.log_event("login_failed", username=username)
                    st.error(str(exc))
    st.stop()


user = login_gate()
LOGIN_REQUIRED = auth.is_login_required()


# ==================================================
# 3. HEADER
# ==================================================

@st.cache_data(ttl=30, show_spinner=False)
def ollama_status() -> tuple[bool, str]:
    """(is the model ready?, short Persian text) - cached so reruns stay fast."""
    from orgmind.llm import get_model

    installed = settings.installed_models(timeout=2.0)
    model = get_model()
    if not installed:
        return False, "Ollama در دسترس نیست"
    ready = model in installed or f"{model}:latest" in installed
    return ready, (f"مدل {model}" if ready else f"مدل {model} نصب نیست")


_ready, _status_text = ollama_status()
_bot = telegram_links.bot_status()
_bot_chip = ('<span class="om-chip ok">● ربات تلگرام روشن</span>' if _bot["running"] else "")
st.markdown(
    f"""<div class="om-hero"><h1>🧠 OrgMind AI</h1>
    <p>دستیار پرسش‌وپاسخ محلی روی اسناد سازمانی، با ارجاع به ماده و صفحه — داده‌ها از رایانهٔ شما بیرون نمی‌رود</p>
    <span class="om-chip{'' if _ready else ' bad'}">{'●' if _ready else '○'} {_status_text}</span>
    <span class="om-chip">نسخه {__version__}</span>{_bot_chip}</div>""",
    unsafe_allow_html=True,
)
_cloud = health.cloud_sync_provider(Path(os.getenv("ORGMIND_DATA_DIR") or _ROOT).resolve())
if _cloud:
    st.error(
        f"پوشهٔ داده داخل {_cloud} است. همگام‌سازی می‌تواند فایل‌های جانبی SQLite را قفل یا خراب کند. "
        "داده را به مسیری بیرون از آن ببر (مثلاً C:\\orgmind_data) و در .env بنویس: ORGMIND_DATA_DIR=C:\\orgmind_data"
    )

if not LOGIN_REQUIRED:
    st.warning(
        "ورود کاربران خاموش است؛ هر کسی که به این صفحه برسد به همهٔ سازمان‌ها دسترسی دارد. "
        "برای استفادهٔ چندکاربره ORGMIND_REQUIRE_LOGIN=1 را در .env بگذار. "
        "هنوز رمزنگاری دیسک و ممیزی امنیتی کامل وجود ندارد."
    )


# ==================================================
# 4. SIDEBAR
# ==================================================

with st.sidebar:
    if LOGIN_REQUIRED:
        st.caption(f"کاربر: {user['username']}" + (" (مدیر کل)" if user["is_admin"] else ""))
        if st.button("خروج"):
            audit.log_event("logout", username=user["username"])
            st.session_state.clear()
            st.rerun()

    st.header("فضای دانش سازمان")

    if user["is_admin"]:
        with st.expander("＋ ایجاد سازمان جدید", expanded=not list_organizations()):
            with st.form("create_org_form", clear_on_submit=True):
                new_org_name = st.text_input("نام سازمان", placeholder="مثلاً دانشگاه نمونه")
                create_clicked = st.form_submit_button("ایجاد سازمان")
            if create_clicked:
                try:
                    org_id = create_organization(new_org_name)
                    audit.log_event("create_org", username=user["username"],
                                    organization_id=org_id, detail=new_org_name)
                    st.rerun()
                except Exception as exc:
                    st.error(str(exc))

    if user["is_admin"]:
        with st.expander("داده نمونه (برای معرفی برنامه)"):
            st.caption("پنج سند خیالی (آموزشی، استخدامی، پیش‌نویس و ابطال‌شده) با دو نسخه از یک آیین‌نامه.")
            if st.button("بارگذاری سازمان نمونه", key="load_demo_sidebar"):
                with st.spinner("در حال ثبت اسناد نمونه…"):
                    demo.load_demo()
                audit.log_event("load_demo", username=user["username"])
                st.rerun()

    if LOGIN_REQUIRED:
        organizations = auth.list_user_organizations(user)
    else:
        organizations = list_organizations()

    if organizations:
        org_by_id = {item["id"]: item for item in organizations}
        selected_id = st.selectbox(
            "سازمان فعال",
            options=list(org_by_id),
            format_func=lambda org_id: org_by_id[org_id]["name"],
        )
    else:
        selected_id = None
        st.info(
            "ابتدا یک سازمان ایجاد کن." if user["is_admin"]
            else "هنوز به هیچ سازمانی دسترسی نداری؛ از مدیر بخواه دسترسی بدهد."
        )

if not selected_id:
    if user["is_admin"]:
        st.markdown("## خوش آمدی 👋 با سه قدم شروع کن")
        c1, c2, c3 = st.columns(3)
        c1.markdown('<div class="om-step"><b>۱. مدل زبانی</b><br>Ollama را اجرا کن و مدل را نصب کن '
                    '(<code>ollama pull qwen3.5:4b</code>). وضعیتش بالای صفحه نمایش داده می‌شود.</div>', unsafe_allow_html=True)
        c2.markdown('<div class="om-step"><b>۲. یک سازمان بساز</b><br>از نوار کناری «ایجاد سازمان جدید» را بزن، '
                    'یا برای معرفی سریع، سازمان نمونه را بارگذاری کن.</div>', unsafe_allow_html=True)
        c3.markdown('<div class="om-step"><b>۳. اسناد را اضافه کن و بپرس</b><br>PDF، Word، Excel یا تصویر را در '
                    'تب «مدیریت اسناد» بارگذاری کن و سؤال بپرس.</div>', unsafe_allow_html=True)
        st.write("")
        if st.button("🚀 بارگذاری سازمان نمونه و شروع", type="primary", key="load_demo_main"):
            with st.spinner("در حال ثبت اسناد نمونه…"):
                demo.load_demo()
            audit.log_event("load_demo", username=user["username"])
            st.rerun()
    st.stop()

org_name = org_by_id[selected_id]["name"]
role = "admin" if not LOGIN_REQUIRED else (auth.role_for(user, selected_id) or "viewer")
CAN_EDIT = auth.ROLE_RANK[role] >= auth.ROLE_RANK["editor"]
CAN_ADMIN = role == "admin"


# ==================================================
# 5. HELPERS
# ==================================================

def _use_suggestion(text: str) -> None:
    st.session_state["question_box"] = text


def location_of(source: dict) -> str:
    parts = []
    if source.get("page_number") is not None:
        parts.append(f"صفحه {source['page_number']}")
    if source.get("section_label"):
        parts.append(source["section_label"])
    return " — ".join(parts) or "محل دقیق ثبت نشده"


def render_ingest_report() -> None:
    """Show the result of the last upload. Kept in session_state so it survives reruns."""
    report = st.session_state.get("ingest_report")
    if not report:
        return
    st.markdown("### نتیجهٔ آخرین پردازش")
    counts = {"indexed": 0, "duplicate": 0, "failed": 0, "error": 0}
    for item in report:
        status = item["status"]
        counts["failed" if status in ("poor_quality", "no_text") else status] += 1
        if status == "indexed" and item.get("partial"):
            st.warning(f"{item['name']}: به‌صورت ناقص ثبت شد؛ {item['chunks']} بخش قابل جست‌وجو (بعضی صفحه‌ها خوانده نشدند).")
        elif status == "indexed":
            st.success(f"{item['name']}: ثبت شد؛ {item['chunks']} بخش قابل جست‌وجو."
                       + (" نسخهٔ قبلی «جایگزین‌شده» علامت خورد." if item.get("replaced") else ""))
        elif status == "poor_quality":
            st.error(f"{item['name']}: ثبت نشد؛ متن قابل‌اعتمادی از فایل استخراج نشد. دلیل در هشدارهای زیر آمده است.")
        elif status == "duplicate":
            st.info(f"{item['name']}: این فایل قبلاً ثبت شده است.")
        elif status == "no_text":
            st.warning(f"{item['name']}: متن قابل جست‌وجو استخراج نشد.")
        else:
            st.error(f"{item['name']}: {item.get('message', 'خطا')}")
        for warning in item.get("warnings", []):
            st.caption(f"هشدار — {warning}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("ثبت موفق", counts["indexed"])
    c2.metric("فایل تکراری", counts["duplicate"])
    c3.metric("بدون متن / بی‌کیفیت", counts["failed"])
    c4.metric("خطا", counts["error"])
    if st.button("بستن گزارش"):
        st.session_state.pop("ingest_report", None)
        st.rerun()


def process_uploads(uploaded_files, metadata: dict, replace_map: dict | None = None) -> None:
    bar = st.progress(0.0, text="شروع پردازش…")
    report = []
    total_files = len(uploaded_files)
    for index, uploaded in enumerate(uploaded_files, start=1):
        name = uploaded.name
        suffix = Path(name).suffix.lower()
        temp_path = None

        def on_progress(stage, done, total, _index=index, _name=name):
            fraction = (_index - 1 + done / max(1, total)) / total_files
            bar.progress(min(1.0, fraction), text=f"{_name} — صفحه {done} از {total}")

        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
                temp_file.write(uploaded.getvalue())
                temp_path = Path(temp_file.name)
            bar.progress((index - 1) / total_files, text=f"{index} از {total_files}: {name}")
            result = ingest_file(
                organization_id=selected_id,
                file_path=temp_path,
                title=Path(name).stem,
                original_filename=name,
                progress_callback=on_progress,
                replaces_document_id=(replace_map or {}).get(name),
                **metadata,
            )
            report.append({
                "name": name,
                "status": result["status"],
                "chunks": result.get("chunk_count", 0),
                "partial": bool(result.get("document")) and result["document"]["status"] == "partial",
                "warnings": result.get("warnings", []),
                "replaced": bool(result.get("replaced_document_id")),
            })
            audit.log_event("upload", username=user["username"], organization_id=selected_id,
                            detail=f"{name} → {result['status']}")
        except Exception as exc:
            report.append({"name": name, "status": "error", "message": str(exc)})
        finally:
            if temp_path:
                temp_path.unlink(missing_ok=True)
    bar.progress(1.0, text="پردازش فایل‌ها پایان یافت.")
    st.session_state["ingest_report"] = report
    st.rerun()  # refresh the document list; the report is re-rendered from session_state


def render_answer(entry: dict) -> None:
    result = entry["result"]
    status = result["status"]
    if status in ("no_evidence", "ai_error"):
        st.warning(result["answer"])
        if result.get("error"):
            st.caption(f"جزئیات فنی: {result['error']}")
    elif status == "invalid_question":
        st.info(result["answer"])
    elif status == "answered":
        if entry.get("cached_at"):
            st.caption(f"⚡ پاسخ ذخیره‌شده ({entry['cached_at']} UTC) — برای پاسخ تازه گزینهٔ «بدون پاسخ ذخیره‌شده» را بزن.")
        st.markdown("### پاسخ")
        st.write(result["answer"])
        with st.expander("📋 متن قابل کپی"):
            st.code(result["answer"], language="text", wrap_lines=True)
        badge = CONFIDENCE_BADGES.get(result.get("confidence"))
        if badge:
            st.caption(badge)

    for warning in result.get("warnings", []):
        st.warning(warning)

    if status == "answered":
        left, mid, right, _ = st.columns([1, 1, 1, 5])
        fb_key = f"fb_{entry['id']}"
        if st.session_state.get(fb_key):
            left.caption("بازخورد ثبت شد ✓")
        else:
            for column, symbol, rating in ((left, "👍", 1), (mid, "👎", -1)):
                if column.button(symbol, key=f"{fb_key}_{rating}"):
                    audit.save_feedback(
                        selected_id, entry["question"], result["answer"], rating,
                        username=user["username"],
                        source_ids=[s["source_id"] for s in result["sources"]],
                    )
                    st.session_state[fb_key] = True
                    st.rerun()
        right.download_button(
            "DOCX", answer_to_docx(entry["question"], result, org_name),
            file_name="orgmind-answer.docx", key=f"dl_docx_{entry['id']}",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
        st.download_button(
            "دریافت پاسخ به‌صورت Markdown",
            answer_to_markdown(entry["question"], result, org_name),
            file_name="orgmind-answer.md", key=f"dl_md_{entry['id']}",
        )

    if result.get("sources"):
        st.markdown("### منابع بازیابی‌شده")
        st.caption("این بخش‌ها واقعاً از اسناد انتخاب‌شده بازیابی شده‌اند؛ پاسخ مدل را با آن‌ها تطبیق بده.")
        for source in result["sources"]:
            with st.expander(f"[{source['source_id']}] {source['title']} | {location_of(source)}"):
                if source.get("note"):
                    st.caption(f"🔗 {source['note']}")
                st.markdown(
                    '<div class="orgmind-excerpt">'
                    + highlight_html(source["excerpt"], entry["question"]).replace("\n", "<br>")
                    + "</div>",
                    unsafe_allow_html=True,
                )
                if source.get("page_number") is not None:
                    if st.checkbox("نمایش متن کامل همین صفحه", key=f"page_{entry['id']}_{source['source_id']}"):
                        for chunk in get_document_chunks(
                            selected_id, source["document_id"], source["page_number"]
                        ):
                            st.write(chunk["content"])


# ==================================================
# 6. TABS
# ==================================================

tab_names = ["نمای کلی", "پرسش از اسناد", "مدیریت اسناد", "مقایسهٔ نسخه‌ها"]
if CAN_ADMIN:
    tab_names += ["مدیریت و گزارش", "تنظیمات"]
if LOGIN_REQUIRED:
    tab_names.append("حساب من")
tab_names.append("وضعیت نسخه")
tabs = st.tabs(tab_names)
tab_overview, tab_qa, tab_docs, tab_compare = tabs[0], tabs[1], tabs[2], tabs[3]
tab_admin = tabs[4] if CAN_ADMIN else None
tab_settings = tabs[5] if CAN_ADMIN else None
tab_about = tabs[-1]
tab_account = tabs[-2] if LOGIN_REQUIRED else None


# ---------------- Overview ----------------

with tab_overview:
    window = st.radio("بازهٔ گزارش", [7, 30, 90], index=1, horizontal=True, format_func=lambda d: f"{d} روز اخیر", key="ov_days")
    all_docs_ov = list_documents(selected_id)
    active_docs = [d for d in all_docs_ov if d["legal_status"] in ("active", "draft")]
    stats = analytics.summary(selected_id, window)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("اسناد قابل استفاده", len(active_docs), help="معتبر و پیش‌نویس؛ ابطال‌شده و جایگزین‌شده شمرده نمی‌شوند")
    k2.metric("بخش‌های قابل جست‌وجو", sum(d["chunk_count"] for d in active_docs))
    k3.metric("تعداد پرسش‌ها", stats["total"])
    k4.metric("نرخ پاسخ‌دهی", "—" if stats["answer_rate"] is None else f"{stats['answer_rate']:.0%}",
              help="سهم پرسش‌هایی که از روی اسناد پاسخ گرفتند")
    k5, k6, k7, k8 = st.columns(4)
    k5.metric("میانگین زمان پاسخ", "—" if stats["avg_latency_ms"] is None else f"{stats['avg_latency_ms'] / 1000:.1f} ثانیه")
    k6.metric("پاسخ از کش", "—" if stats["cached_share"] is None else f"{stats['cached_share']:.0%}")
    rated = stats["feedback_good"] + stats["feedback_bad"]
    k7.metric("رضایت کاربران", "—" if not rated else f"{stats['feedback_good'] / rated:.0%}", help=f"{rated} بازخورد 👍/👎")
    k8.metric("کاربران فعال", stats["users"])

    if stats["total"] == 0:
        st.info("هنوز پرسشی ثبت نشده است. به تب «پرسش از اسناد» برو و چند سؤال بپرس؛ نمودارها و «خلأهای دانشی» اینجا پر می‌شوند.")
    else:
        import pandas as pd

        left, right = st.columns(2)
        with left:
            st.markdown("**پرسش‌ها در هر روز**")
            frame = pd.DataFrame(analytics.daily_counts(selected_id, min(window, 30))).set_index("date")
            st.bar_chart(frame[["answered", "unanswered"]], color=["#0f766e", "#f59e0b"])
            st.caption("سبز: پاسخ‌داده‌شده — نارنجی: بدون پاسخ از اسناد")
        with right:
            st.markdown("**سندهایی که بیشتر به آن‌ها ارجاع شده**")
            top = analytics.top_documents(selected_id, window)
            if top:
                st.bar_chart(pd.DataFrame(top).set_index("title")[["count"]], color="#0f766e", horizontal=True)
            else:
                st.caption("هنوز پاسخی با ارجاع ثبت نشده است.")

        st.markdown("### خلأهای دانشی: پرسش‌هایی که اسناد فعلی جوابشان را ندارند")
        gaps = analytics.knowledge_gaps(selected_id, window)
        if gaps:
            st.dataframe(
                [{"سؤال": g["question"], "تعداد": g["count"], "وضعیت": g["kinds"], "آخرین بار (UTC)": g["last"]} for g in gaps],
                hide_index=True,
            )
            st.caption("این فهرست می‌گوید کدام سند را باید اضافه یا کامل کنی. بعد از افزودن سند، همان پرسش را دوباره بپرس.")
        else:
            st.success("در این بازه همهٔ پرسش‌ها با شواهد کافی پاسخ گرفته‌اند.")

    st.markdown("### آخرین پرسش‌ها")
    recent = analytics.recent_questions(selected_id, 8)
    if recent:
        status_fa = {"answered": "پاسخ داده شد", "no_evidence": "در اسناد نبود", "ai_error": "خطای مدل", "invalid_question": "نامعتبر"}
        st.dataframe(
            [{"زمان (UTC)": r["ts"], "کاربر": r["username"] or "", "سؤال": r["question"],
              "نتیجه": status_fa.get(r["status"], r["status"]), "کش": "✓" if r["cached"] else ""} for r in recent],
            hide_index=True,
        )


# ---------------- Q&A ----------------

with tab_qa:
    st.subheader("از اسناد سازمان سؤال بپرس")
    history = st.session_state.setdefault("history", {}).setdefault(selected_id, [])
    my_quota = quota.status(user) if LOGIN_REQUIRED else None
    if my_quota and not my_quota["unlimited"]:
        q_left, q_right = st.columns(2)
        q_left.markdown("سهمیهٔ امروز" + ui_theme.usage_bar(my_quota["used_today"], my_quota["daily"]),
                        unsafe_allow_html=True)
        q_right.markdown("سهمیهٔ ۳۰ روز اخیر" + ui_theme.usage_bar(my_quota["used_month"], my_quota["monthly"]),
                         unsafe_allow_html=True)

    if history:
        with st.expander(f"گفت‌وگوی جاری ({len(history)} سؤال)"):
            for turn in history:
                st.markdown(f'<div class="om-q"><b>سؤال:</b> {html.escape(turn["question"])}</div>'
                            f'<div class="om-a">{html.escape(turn["answer"][:600])}'
                            f'{"…" if len(turn["answer"]) > 600 else ""}</div>', unsafe_allow_html=True)
            if st.button("شروع گفت‌وگوی جدید"):
                history.clear()
                st.session_state.pop("last", None)
                st.rerun()

    suggestions = list(dict.fromkeys(
        analytics.popular_questions(selected_id, 4)
        + (demo.SUGGESTED_QUESTIONS if org_name == demo.DEMO_ORG_NAME else [])
    ))[:6]
    if suggestions:
        st.caption("پرسش‌های پیشنهادی (با یک کلیک در کادر پایین قرار می‌گیرد):")
        chip_columns = st.columns(3)
        for index, text in enumerate(suggestions):
            chip_columns[index % 3].button(f"💡 {text}", key=f"sugg_{index}", on_click=_use_suggestion, args=(text,))

    with st.form("question_form"):
        question = st.text_area(
            "سؤال",
            placeholder="مثلاً طبق آیین‌نامه آموزشی، شرایط حذف اضطراری درس چیست؟",
            height=100,
            key="question_box",
        )
        include_inactive = st.checkbox("اسناد جایگزین‌شده و ابطال‌شده هم جست‌وجو شوند")
        fresh = st.checkbox("بدون پاسخ ذخیره‌شده (پاسخ تازه از مدل بگیر)")
        ask_clicked = st.form_submit_button("جست‌وجو و پاسخ", type="primary")

    if ask_clicked:
        try:
            service.begin_ask(user, selected_id, question, channel="web", rate_limit=ASK_LIMIT_PER_MINUTE)
        except service.AskDenied as denied:
            st.error(denied.message)
            ask_clicked = False

    if ask_clicked:
        started_at = time.perf_counter()
        # A follow-up («و برای پاره‌وقت‌ها؟») needs the chat history and is never cached;
        # a self-contained question is answered from the documents alone.
        chat_history = history if (history and is_follow_up(question)) else None
        stand_alone = chat_history is None
        cached = None
        if stand_alone and not fresh:
            cached = cache.get_cached(selected_id, question, include_inactive)
        with st.spinner("در حال جست‌وجو در اسناد…"):
            prepared = (
                {"status": "cached"} if cached
                else prepare_answer(selected_id, question, history=chat_history, include_inactive=include_inactive)
            )
        if cached:
            result = cached["result"]
        elif prepared["status"] == "ready":
            if is_ai_configured():
                try:
                    with st.chat_message("assistant"):
                        text = st.write_stream(stream_answer(prepared))
                    result = finalize_answer(prepared, text)
                    if stand_alone:
                        cache.put_cached(selected_id, question, result, include_inactive)
                except Exception as exc:
                    logger.exception("answer generation failed")
                    result = failed_answer(prepared, exc)
            else:
                result = failed_answer(prepared, RuntimeError("مدل محلی تنظیم نشده است (.env را بررسی کن)."))
        else:
            result = prepared
        service.finish_ask(user, selected_id, question, result, channel="web",
                           cached=bool(cached), started_at=started_at)
        entry_id = st.session_state.get("entry_counter", 0) + 1
        st.session_state["entry_counter"] = entry_id
        st.session_state["last"] = {
            "id": entry_id, "org": selected_id, "question": question.strip(), "result": result,
            "cached_at": cached["created_at"] if cached else None,
        }
        if result["status"] == "answered":
            history.append({"question": question.strip(), "answer": result["answer"]})
        st.rerun()

    last = st.session_state.get("last")
    if last and last["org"] == selected_id:
        st.markdown(f'<div class="om-q"><b>سؤال:</b> {html.escape(last["question"])}</div>', unsafe_allow_html=True)
        render_answer(last)


# ---------------- Documents ----------------

with tab_docs:
    render_ingest_report()

    if CAN_EDIT:
        st.subheader("افزودن سند به پایگاه دانش")
        st.write("فایل‌های PDF، Word، Excel، متنی و تصویر را انتخاب کن.")
        uploaded_files = st.file_uploader(
            "انتخاب فایل‌ها",
            type=[ext.lstrip(".") for ext in sorted(SUPPORTED_EXTENSIONS)],
            accept_multiple_files=True,
            help="PDF، DOCX، XLSX/XLSM، TXT، MD، CSV و تصاویر رایج. فایل‌های DOC و XLS قدیمی پشتیبانی نمی‌شوند.",
        )
        replace_map: dict[str, str] = {}
        if uploaded_files:
            existing_docs = list_documents(selected_id)
            if existing_docs:
                st.markdown("**نسخهٔ جدید یک سند موجود است؟** (اختیاری)")
                by_id = {d["id"]: d for d in existing_docs}
                for uploaded in uploaded_files:
                    similar = find_similar_documents(selected_id, Path(uploaded.name).stem)
                    if similar:
                        st.info(f"«{uploaded.name}» شبیه «{similar[0]['title']}» (نسخهٔ {similar[0]['version']}) است.")
                    choice = st.selectbox(
                        f"«{uploaded.name}» جایگزین کدام سند شود؟",
                        [None] + list(by_id),
                        format_func=lambda i: "— هیچ (سند جدید) —" if i is None else f"{by_id[i]['title']} (نسخهٔ {by_id[i]['version']})",
                        key=f"replace_{uploaded.name}",
                    )
                    if choice:
                        replace_map[uploaded.name] = choice
                if replace_map:
                    st.caption("سند قبلی بعد از ثبت موفق نسخهٔ جدید، «جایگزین‌شده» می‌شود و در پاسخ‌ها نمی‌آید.")
        with st.expander("ویژگی‌های حقوقی سند (اختیاری؛ برای همهٔ فایل‌های این دسته)"):
            legal_status = st.selectbox(
                "وضعیت", list(LEGAL_STATUSES), format_func=LEGAL_LABELS.get, key="up_status"
            )
            approved_at = st.text_input("تاریخ تصویب", key="up_date", placeholder="مثلاً ۱۴۰۳/۰۵/۱۲")
            doc_number = st.text_input("شمارهٔ سند", key="up_number")
            notes = st.text_area("یادداشت", key="up_notes", height=70)
        if st.button("پردازش و ثبت اسناد", type="primary", disabled=not uploaded_files):
            process_uploads(uploaded_files, {
                "legal_status": legal_status, "approved_at": approved_at or None,
                "doc_number": doc_number or None, "notes": notes or None,
            }, replace_map)
    else:
        st.info("نقش تو در این سازمان «مشاهده‌گر» است و فقط می‌تواند سؤال بپرسد.")

    st.subheader("اسناد ثبت‌شده")
    docs = list_documents(selected_id)
    if not docs:
        st.info("هنوز سندی برای این سازمان ثبت نشده است.")
    else:
        f_text, f_status = st.columns([2, 1])
        text_filter = f_text.text_input("جست‌وجو در عنوان یا نام فایل", key="doc_filter", placeholder="بخشی از نام سند…")
        status_filter = f_status.multiselect("وضعیت حقوقی", list(LEGAL_STATUSES), format_func=LEGAL_LABELS.get,
                                             key="doc_status_filter")
        shown_docs = [d for d in docs
                      if (not text_filter or text_filter.strip().lower() in (d["title"] + " " + d["original_filename"]).lower())
                      and (not status_filter or d["legal_status"] in status_filter)]
        if not shown_docs:
            st.info("سندی با این فیلتر پیدا نشد.")
        st.dataframe(
            [{
                "عنوان": d["title"], "نام فایل": d["original_filename"], "فرمت": d["file_extension"],
                "بخش‌ها": d["chunk_count"], "استخراج": EXTRACTION_LABELS.get(d["status"], d["status"]),
                "وضعیت حقوقی": LEGAL_LABELS.get(d["legal_status"], d["legal_status"]),
                "نسخه": d["version"],
                "تاریخ تصویب": d["approved_at"] or "", "شماره": d["doc_number"] or "",
            } for d in shown_docs],
            hide_index=True,
        )
        st.caption(f"نمایش {len(shown_docs)} از {len(docs)} سند")

        if CAN_EDIT:
            st.subheader("ویرایش و مدیریت یک سند")
            doc_by_id = {d["id"]: d for d in docs}
            chosen_id = st.selectbox(
                "سند", list(doc_by_id), format_func=lambda i: doc_by_id[i]["title"], key="manage_doc"
            )
            doc = doc_by_id[chosen_id]
            with st.form(f"edit_doc_{chosen_id}"):
                new_title = st.text_input("عنوان", value=doc["title"])
                new_status = st.selectbox(
                    "وضعیت حقوقی", list(LEGAL_STATUSES),
                    index=list(LEGAL_STATUSES).index(doc["legal_status"]),
                    format_func=LEGAL_LABELS.get,
                )
                new_date = st.text_input("تاریخ تصویب", value=doc["approved_at"] or "")
                new_number = st.text_input("شماره سند", value=doc["doc_number"] or "")
                new_notes = st.text_area("یادداشت", value=doc["notes"] or "", height=70)
                if st.form_submit_button("ذخیرهٔ تغییرات"):
                    try:
                        update_document_metadata(
                            selected_id, chosen_id, title=new_title, legal_status=new_status,
                            approved_at=new_date, doc_number=new_number, notes=new_notes,
                        )
                        audit.log_event("edit_document", username=user["username"],
                                        organization_id=selected_id, detail=f"{doc['title']} → {new_status}")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))

            chain = get_version_chain(selected_id, chosen_id)
            if len(chain) > 1:
                st.caption("نسخه‌ها: " + " ← ".join(
                    f"v{d['version']} «{d['title']}» ({LEGAL_LABELS.get(d['legal_status'], d['legal_status'])})"
                    for d in chain))
            with st.expander("اعداد، مهلت‌ها و مبالغ این سند (استخراج خودکار بدون مدل)"):
                if st.checkbox("نمایش جدول", key=f"facts_{chosen_id}"):
                    found = extract_document_facts(selected_id, chosen_id)
                    if found:
                        st.dataframe(
                            [{"نوع": KIND_LABELS.get(f["kind"], f["kind"]), "عبارت": f["text"],
                              "مقدار": f["value"], "واحد": f["unit"], "قید": f["qualifier"],
                              "نوع حکم": MODALITY_LABELS.get(f["modality"], ""),
                              "بخش": f["section_label"] or "", "صفحه": f["page_number"],
                              "جمله": f["context"]} for f in found],
                            hide_index=True,
                        )
                        st.download_button("دریافت CSV (قابل باز شدن در Excel)", facts_to_csv(found),
                                           file_name=f"facts-{doc['title']}.csv", key=f"facts_csv_{chosen_id}")
                        st.caption("استخراج با الگو انجام می‌شود؛ عبارت‌های غیرمعمول را ممکن است نبیند. هر ردیف را با متن سند تطبیق بده.")
                    else:
                        st.info("عدد، مهلت یا مبلغی پیدا نشد.")

            stored = Path(doc["stored_path"])
            if stored.is_file():
                st.download_button(
                    "دریافت فایل اصلی", stored.read_bytes(),
                    file_name=doc["original_filename"], key=f"dl_orig_{chosen_id}",
                )
            if CAN_ADMIN:
                confirm = st.checkbox("مطمئنم؛ این سند و همهٔ بخش‌هایش برای همیشه حذف شود", key=f"del_ok_{chosen_id}")
                if st.button("حذف سند", disabled=not confirm, key=f"del_{chosen_id}"):
                    removed = delete_document(selected_id, chosen_id)
                    if removed:
                        Path(removed["stored_path"]).unlink(missing_ok=True)
                        audit.log_event("delete_document", username=user["username"],
                                        organization_id=selected_id, detail=removed["title"])
                    st.rerun()


# ---------------- Compare ----------------

with tab_compare:
    st.subheader("مقایسهٔ دو نسخهٔ یک سند، ماده‌به‌ماده")
    all_docs = list_documents(selected_id)
    if len(all_docs) < 2:
        st.info("برای مقایسه حداقل دو سند لازم است.")
    else:
        by_id = {d["id"]: d for d in all_docs}
        label = lambda i: f"{by_id[i]['title']} (نسخهٔ {by_id[i]['version']}، {LEGAL_LABELS.get(by_id[i]['legal_status'], '')})"  # noqa: E731
        newest = max(all_docs, key=lambda d: (d["version"], d["uploaded_at"]))
        default_old = newest["replaces_id"] if newest.get("replaces_id") in by_id else next(
            (d["id"] for d in all_docs if d["id"] != newest["id"]), newest["id"])
        c_old, c_new = st.columns(2)
        old_id = c_old.selectbox("نسخهٔ قدیم", list(by_id), index=list(by_id).index(default_old),
                                 format_func=label, key="cmp_old")
        new_id = c_new.selectbox("نسخهٔ جدید", list(by_id), index=list(by_id).index(newest["id"]),
                                 format_func=label, key="cmp_new")
        if old_id == new_id:
            st.warning("دو سند متفاوت انتخاب کن.")
        else:
            diff = compare_documents(selected_id, old_id, new_id)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("تغییرکرده", diff["summary"]["modified"])
            m2.metric("اضافه‌شده", diff["summary"]["added"])
            m3.metric("حذف‌شده", diff["summary"]["removed"])
            m4.metric("بدون تغییر", diff["summary"]["unchanged"])
            for item in diff["modified"]:
                with st.expander(f"✏️ {item['label']} — شباهت {item['similarity']:.0%}"):
                    st.markdown('<div class="orgmind-excerpt">' + diff_to_html(item["ops"]) + "</div>",
                                unsafe_allow_html=True)
            for item in diff["added"]:
                with st.expander(f"➕ {item['label']} (اضافه شده)"):
                    st.write(item["text"])
            for item in diff["removed"]:
                with st.expander(f"➖ {item['label']} (حذف شده)"):
                    st.write(item["text"])
            st.caption("متن سبز اضافه و متن قرمز حذف شده است. مقایسه بر اساس شمارهٔ ماده است؛ اگر شماره‌گذاری عوض شده باشد، ماده‌ها «حذف + اضافه» دیده می‌شوند.")
            st.download_button(
                "دریافت گزارش مقایسه (Markdown)",
                comparison_to_markdown(diff, by_id[old_id]["title"], by_id[new_id]["title"]),
                file_name="comparison.md",
            )


# ---------------- Admin ----------------

if tab_admin is not None:
    with tab_admin:
        if LOGIN_REQUIRED and user["is_admin"]:
            st.info("برای ساخت کاربر با سقف مصرف، دسترسی سازمان‌ها و اتصال ربات تلگرام از «پنل مدیریت» استفاده کن "
                    "(فایل admin.bat) — ساده‌تر است.")
            st.subheader("کاربران")
            with st.form("new_user_form", clear_on_submit=True):
                u_name = st.text_input("نام کاربری")
                u_pass = st.text_input("رمز عبور", type="password")
                u_admin = st.checkbox("مدیر کل (دسترسی به همهٔ سازمان‌ها)")
                if st.form_submit_button("ساخت کاربر"):
                    try:
                        auth.create_user(u_name, u_pass, is_admin=u_admin)
                        audit.log_event("create_user", username=user["username"], detail=u_name)
                        st.success("کاربر ساخته شد.")
                    except auth.AuthError as exc:
                        st.error(str(exc))
            users = auth.list_users()
            if users:
                st.dataframe(
                    [{"کاربر": u["username"], "مدیر کل": bool(u["is_admin"]),
                      "فعال": bool(u["is_active"])} for u in users],
                    hide_index=True,
                )
                with st.form("grant_form"):
                    g_user = st.selectbox("کاربر", [u["id"] for u in users],
                                          format_func=lambda i: next(u["username"] for u in users if u["id"] == i))
                    g_role = st.selectbox("نقش در «" + org_name + "»", ["viewer", "editor", "admin"],
                                          format_func={"viewer": "مشاهده‌گر", "editor": "ویرایشگر", "admin": "مدیر"}.get)
                    if st.form_submit_button("ثبت دسترسی"):
                        auth.grant_access(g_user, selected_id, g_role)
                        audit.log_event("grant_access", username=user["username"],
                                        organization_id=selected_id, detail=f"{g_user}:{g_role}")
                        st.success("دسترسی ثبت شد.")

        if LOGIN_REQUIRED and user["is_admin"]:
            st.subheader("توکن‌های API")
            st.caption("برای اتصال برنامه‌های دیگر به REST API (python -m uvicorn orgmind.api:app).")
            all_users = auth.list_users()
            if all_users:
                with st.form("token_form", clear_on_submit=True):
                    t_user = st.selectbox("کاربر", [u["id"] for u in all_users],
                                          format_func=lambda i: next(u["username"] for u in all_users if u["id"] == i))
                    t_name = st.text_input("نام توکن", placeholder="مثلاً گزارش هفتگی")
                    if st.form_submit_button("ساخت توکن"):
                        try:
                            token_value = auth.create_api_token(t_user, t_name)
                            audit.log_event("create_token", username=user["username"], detail=t_name)
                            st.success("توکن ساخته شد. همین حالا ذخیره‌اش کن؛ دوباره نمایش داده نمی‌شود:")
                            st.code(token_value)
                        except auth.AuthError as exc:
                            st.error(str(exc))
            tokens = auth.list_api_tokens()
            if tokens:
                st.dataframe([{"شناسه": t["id"], "کاربر": t["username"], "نام": t["name"],
                               "آخرین استفاده": t["last_used_at"] or "", "باطل": bool(t["revoked"])}
                              for t in tokens], hide_index=True)
                active = [t for t in tokens if not t["revoked"]]
                if active:
                    revoke_id = st.selectbox("توکن برای ابطال", [t["id"] for t in active],
                                             format_func=lambda i: next(f"{t['username']} — {t['name']}" for t in active if t["id"] == i))
                    if st.button("ابطال توکن"):
                        auth.revoke_api_token(revoke_id)
                        audit.log_event("revoke_token", username=user["username"], detail=revoke_id)
                        st.rerun()

        st.subheader("پاسخ‌های ذخیره‌شده و پشتیبان")
        cstats = cache.cache_stats(selected_id)
        k1, k2 = st.columns(2)
        k1.metric("پاسخ‌های ذخیره‌شده", cstats["entries"])
        k2.metric("دفعات استفاده از کش", cstats["hits"])
        if st.button("پاک کردن کش این سازمان"):
            cache.clear_cache(selected_id)
            st.rerun()
        if st.button("ساخت پشتیبان کامل (پایگاه داده + فایل‌های اصلی)"):
            try:
                created = backup.create_backup(Path(DATA_DIR) / "backups")
                audit.log_event("backup", username=user["username"], detail=created.name)
                st.success(f"ذخیره شد: {created}")
                if created.stat().st_size < 200 * 1024 * 1024:
                    st.download_button("دریافت فایل پشتیبان", created.read_bytes(), file_name=created.name)
            except Exception as exc:
                st.error(str(exc))

        st.download_button(
            "دریافت گزارش پرسش‌ها (CSV برای Excel)", analytics.qa_to_csv(selected_id),
            file_name="orgmind-questions.csv", key="qa_csv",
        )

        st.subheader("بازخورد پاسخ‌ها")
        stats = audit.feedback_stats(selected_id)
        f1, f2 = st.columns(2)
        f1.metric("👍 خوب", stats["good"])
        f2.metric("👎 بد", stats["bad"])
        bad_questions = audit.bad_feedback_questions(selected_id)
        if bad_questions:
            st.download_button(
                "دریافت پرسش‌های ناموفق برای eval/questions.json",
                json.dumps([{"question": q, "expect": {}} for q in bad_questions],
                           ensure_ascii=False, indent=2),
                file_name="questions.to-fill.json",
            )

        st.subheader("گزارش ممیزی (۲۰۰ رویداد آخر)")
        events = audit.list_events(200, organization_id=selected_id)
        if events:
            st.dataframe(
                [{"زمان (UTC)": e["ts"], "کاربر": e["username"], "رویداد": e["action"],
                  "جزئیات": e["detail"] or ""} for e in events],
                hide_index=True,
            )
        else:
            st.info("هنوز رویدادی ثبت نشده است.")


# ---------------- Settings ----------------

if tab_settings is not None:
    with tab_settings:
        st.subheader("تنظیمات برنامه")
        st.caption(f"تغییرها در فایل {ENV_PATH.name} ذخیره می‌شوند (نسخهٔ قبلی با پسوند .bak می‌ماند). "
                   "آدرس Ollama، پوشهٔ داده و ورود کاربران عمداً از اینجا قابل تغییر نیستند.")
        models_installed = settings.installed_models()
        current = settings.current_values()
        with st.form("settings_form"):
            new_values: dict[str, str] = {}
            for key, (kind, low, high, _default, restart, label) in settings.EDITABLE.items():
                shown = label + (" ⟳" if restart else "")
                widget_key = f"set_{key}"
                value = current[key]
                if key == "OLLAMA_MODEL" and models_installed:
                    options = models_installed if value in models_installed else [value] + models_installed
                    new_values[key] = st.selectbox(shown, options, index=options.index(value), key=widget_key)
                elif kind == "bool":
                    new_values[key] = "1" if st.checkbox(shown, value=value == "1", key=widget_key) else "0"
                elif kind == "int":
                    new_values[key] = str(int(st.number_input(shown, min_value=int(low), max_value=int(high),
                                                              value=int(float(value)), step=1, key=widget_key)))
                elif kind == "float":
                    new_values[key] = str(st.number_input(shown, min_value=float(low), max_value=float(high),
                                                          value=float(value), step=0.05 if high <= 1 else 0.5, key=widget_key))
                else:
                    new_values[key] = st.text_input(shown, value=value, key=widget_key)
            save_settings = st.form_submit_button("ذخیرهٔ تنظیمات", type="primary")
        st.caption("⟳ یعنی بعد از راه‌اندازی مجدد برنامه اعمال می‌شود.")
        if not models_installed:
            st.warning("فهرست مدل‌های Ollama خوانده نشد؛ نام مدل را دستی بنویس یا Ollama را اجرا کن.")
        if save_settings:
            try:
                changed = settings.update_env(ENV_PATH, new_values)
                restart_needed = settings.apply_to_process(new_values)
                if changed:
                    audit.log_event("change_settings", username=user["username"], detail=", ".join(changed))
                    logger.info("settings changed: %s", ", ".join(changed))
                    ollama_status.clear()
                    st.success("ذخیره شد: " + "، ".join(settings.EDITABLE[k][5] for k in changed))
                    if any(k in restart_needed for k in changed):
                        st.info("برای اعمال تنظیم‌های علامت‌دار (⟳) برنامه را ببند و دوباره اجرا کن.")
                else:
                    st.info("تغییری وجود نداشت.")
            except settings.SettingsError as exc:
                st.error(str(exc))
        with st.expander("گزارش خطاها و رویدادهای برنامه (۶۰ خط آخر)"):
            lines = logging_setup.tail(60)
            st.code("\n".join(lines) if lines else "هنوز چیزی ثبت نشده است.", language="text")


# ---------------- My account ----------------

if tab_account is not None:
    with tab_account:
        st.subheader(f"حساب من — {user['username']}")
        mine = quota.status(user)
        a1, a2, a3 = st.columns(3)
        a1.metric("پرسش‌های امروز", mine["used_today"], help=None if mine["unlimited"] else f"سقف: {mine['daily'] or 'نامحدود'}")
        a2.metric("۳۰ روز اخیر", mine["used_month"], help=None if mine["unlimited"] else f"سقف: {mine['monthly'] or 'نامحدود'}")
        a3.metric("اعتبار حساب", mine["expires_at"] or "بدون انقضا")
        if not mine["unlimited"]:
            st.markdown(ui_theme.usage_bar(mine["used_today"], mine["daily"]) if mine["daily"]
                        else ui_theme.usage_bar(mine["used_month"], mine["monthly"]), unsafe_allow_html=True)

        st.markdown("### تغییر رمز عبور")
        with st.form("change_password_form", clear_on_submit=True):
            old_password = st.text_input("رمز فعلی", type="password")
            new_password = st.text_input("رمز جدید (حداقل ۸ نویسه)", type="password")
            repeat_password = st.text_input("تکرار رمز جدید", type="password")
            if st.form_submit_button("تغییر رمز"):
                try:
                    if new_password != repeat_password:
                        raise auth.AuthError("دو رمز جدید یکسان نیستند.")
                    auth.change_password(user["id"], old_password, new_password)
                    audit.log_event("change_password", username=user["username"])
                    st.success("رمز عبور تغییر کرد.")
                except auth.AuthError as exc:
                    st.error(str(exc))

        st.markdown("### ربات تلگرام")
        if not telegram_bot.bot_token():
            st.caption("ربات تلگرام هنوز توسط مدیر راه‌اندازی نشده است.")
        else:
            link = telegram_links.link_for_user(user["id"])
            if link:
                st.success("تلگرام تو به این حساب وصل است" + (f" (@{link['telegram_username']})" if link["telegram_username"] else "") + ".")
                if st.button("جدا کردن تلگرام"):
                    telegram_links.unlink_user(user["id"])
                    audit.log_event("telegram_unlink", username=user["username"])
                    st.rerun()
            else:
                st.caption("برای پرسیدن از طریق تلگرام، یک کد اتصال بساز و آن را به بات بفرست.")
                if st.button("ساخت کد اتصال"):
                    st.session_state["my_link_code"] = telegram_links.create_link_code(user["id"])
                if st.session_state.get("my_link_code"):
                    bot_name = telegram_links.bot_status()["username"]
                    st.code(f"/start {st.session_state['my_link_code']}", language="text")
                    st.caption(("در گفت‌وگوی @" + bot_name + " " if bot_name else "در گفت‌وگوی بات ")
                               + "این متن را بفرست. کد ۳۰ دقیقه اعتبار دارد و فقط یک‌بار کار می‌کند.")


# ---------------- About ----------------

with tab_about:
    st.subheader("وضعیت و تنظیمات")
    report = get_configuration_report()
    from orgmind import embeddings
    st.markdown(
        f"""
        - مدل زبانی: `{report['model']}` — پنجرهٔ متن `{report['num_ctx']}` توکن
        - جست‌وجوی معنایی (embedding): {'فعال — `' + embeddings.get_embed_model() + '`' if embeddings.is_enabled() else 'خاموش (فقط جست‌وجوی واژگانی FTS5)'}
        - ورود کاربران: {'روشن' if LOGIN_REQUIRED else 'خاموش'}
        - نقش تو در این سازمان: `{role}`
        """
    )
    if st.button("اجرای بررسی سلامت (Ollama، مدل‌ها، OCR، دیسک)"):
        with st.spinner("در حال بررسی…"):
            for check in health.run_health_checks():
                icon = {True: "✅", False: "❌", None: "➖"}[check["ok"]]
                st.markdown(f"{icon} **{check['name']}** — {check['detail']}")
    st.markdown(
        """
        **محدودیت‌ها:** OCR به نصب جداگانهٔ Tesseract و زبان فارسی نیاز دارد. فایل‌های قدیمی DOC/XLS،
        جدول‌های پیچیده، دست‌نویس و اسکن‌های کم‌کیفیت ممکن است درست استخراج نشوند. پاسخ مدل ممکن است
        اشتباه باشد؛ همیشه با متن منبع تطبیق بده.
        """
    )
