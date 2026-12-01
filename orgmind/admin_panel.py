"""Admin panel: add users, set usage limits, connect the Telegram bot. Run it with admin.bat or

    python -m streamlit run orgmind/admin_panel.py --server.port 8502

Only a global administrator can sign in. The panel works whether or not ORGMIND_REQUIRE_LOGIN
is on for the main application.
"""
from __future__ import annotations

import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import streamlit as st

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from orgmind import __version__, admin_tools, analytics, audit, auth, quota, settings, telegram_bot, telegram_links, ui_theme  # noqa: E402
from orgmind.database import initialize_database, list_organizations  # noqa: E402

ENV_PATH = Path(os.getenv("ORGMIND_ENV_FILE") or Path(_ROOT) / ".env")
SESSION_MINUTES = float(os.getenv("ORGMIND_SESSION_MINUTES", "480"))
ROLE_OPTIONS = {None: "بدون دسترسی", "viewer": "مشاهده‌گر (فقط سؤال)", "editor": "ویرایشگر (سند هم اضافه می‌کند)",
                "admin": "مدیر سازمان"}
STATUS_FA = {"answered": "پاسخ داده شد", "no_evidence": "در اسناد نبود", "ai_error": "خطای مدل",
             "invalid_question": "نامعتبر"}

st.set_page_config(page_title="پنل مدیریت OrgMind", page_icon="🛠️", layout="wide")
st.markdown(ui_theme.CSS, unsafe_allow_html=True)
initialize_database()


# ====================================================================== login

def login_gate() -> dict:
    user = st.session_state.get("panel_user")
    if user:
        idle = time.time() - st.session_state.get("panel_seen", time.time())
        if SESSION_MINUTES > 0 and idle > SESSION_MINUTES * 60:
            st.session_state.clear()
            st.session_state["panel_notice_text"] = "نشست به‌دلیل بی‌فعالیتی بسته شد؛ دوباره وارد شو."
            st.rerun()
        st.session_state["panel_seen"] = time.time()
        # a disabled or demoted admin loses access immediately
        fresh = auth.get_user(user["id"])
        if fresh is None or not fresh["is_active"] or not fresh["is_admin"]:
            st.session_state.clear()
            st.rerun()
        return user

    st.markdown('<div class="om-hero"><h1>🛠️ پنل مدیریت OrgMind</h1>'
                '<p>افزودن کاربر، تعیین سقف مصرف و اتصال ربات تلگرام</p></div>', unsafe_allow_html=True)
    if st.session_state.get("panel_notice_text"):
        st.warning(st.session_state.pop("panel_notice_text"))
    left, middle, _ = st.columns([1, 1.2, 1])
    with middle:
        if not auth.has_any_user():
            st.info("هنوز کاربری وجود ندارد. اولین کاربر، مدیر کل خواهد بود.")
            with st.form("bootstrap"):
                name = st.text_input("نام کاربری مدیر")
                password = st.text_input("رمز عبور (حداقل ۸ نویسه)", type="password")
                again = st.text_input("تکرار رمز عبور", type="password")
                if st.form_submit_button("ساخت مدیر", type="primary"):
                    try:
                        if password != again:
                            raise auth.AuthError("دو رمز عبور یکسان نیستند.")
                        auth.create_user(name, password, is_admin=True)
                        audit.log_event("bootstrap_admin", username=name)
                        st.success("مدیر ساخته شد؛ حالا وارد شو.")
                        st.rerun()
                    except auth.AuthError as exc:
                        st.error(str(exc))
        else:
            with st.form("login"):
                name = st.text_input("نام کاربری")
                password = st.text_input("رمز عبور", type="password")
                if st.form_submit_button("ورود", type="primary"):
                    try:
                        found = auth.authenticate(name, password)
                        if not found["is_admin"]:
                            audit.log_event("panel_denied", username=name)
                            raise auth.AuthError("این پنل فقط برای مدیر کل است.")
                        st.session_state["panel_user"] = found
                        st.session_state["panel_seen"] = time.time()
                        audit.log_event("panel_login", username=name)
                        st.rerun()
                    except auth.AuthError as exc:
                        st.error(str(exc))
    st.stop()


admin = login_gate()


# ====================================================================== header

def show_notices() -> None:
    """One-time secrets (passwords, link codes) stay visible until the admin closes them."""
    for index, notice in enumerate(list(st.session_state.get("panel_notices", []))):
        st.markdown(f'<div class="om-secret"><b>{notice["title"]}</b></div>', unsafe_allow_html=True)
        for label, value in notice["items"]:
            st.caption(label)
            st.code(value, language="text")
        if notice.get("hint"):
            st.caption(notice["hint"])
        if st.button("بستن", key=f"close_notice_{index}"):
            st.session_state["panel_notices"].pop(index)
            st.rerun()


def add_notice(title: str, items: list[tuple[str, str]], hint: str = "") -> None:
    st.session_state.setdefault("panel_notices", []).insert(0, {"title": title, "items": items, "hint": hint})


bot = telegram_links.bot_status()
token_set = bool(telegram_bot.bot_token())
if bot["running"]:
    bot_chip = f'<span class="om-chip ok">● ربات روشن است{(" — @" + bot["username"]) if bot["username"] else ""}</span>'
elif token_set:
    bot_chip = '<span class="om-chip bad">○ ربات خاموش است (bot.bat را اجرا کن)</span>'
else:
    bot_chip = '<span class="om-chip bad">○ توکن ربات تنظیم نشده</span>'
st.markdown(
    f'<div class="om-hero"><h1>🛠️ پنل مدیریت OrgMind</h1><p>کاربران، سقف مصرف و ربات تلگرام</p>'
    f'{bot_chip}<span class="om-chip">مدیر: {admin["username"]}</span>'
    f'<span class="om-chip">نسخه {__version__}</span></div>', unsafe_allow_html=True)
top_left, top_right = st.columns([6, 1])
with top_right:
    if st.button("خروج"):
        audit.log_event("panel_logout", username=admin["username"])
        st.session_state.clear()
        st.rerun()
show_notices()

tab_users, tab_new, tab_usage, tab_bot, tab_defaults = st.tabs(
    ["👥 کاربران", "➕ کاربر جدید", "📊 مصرف", "🤖 ربات تلگرام", "⚙️ پیش‌فرض‌ها"])
organizations = list_organizations()
org_names = {o["id"]: o["name"] for o in organizations}


def limit_text(value: int) -> str:
    return str(value) if value else "نامحدود"


# ====================================================================== users

with tab_users:
    overview = admin_tools.user_overview()
    today_total = sum(row["used_today"] for row in overview)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("کاربران", len(overview))
    c2.metric("فعال", sum(1 for r in overview if r["is_active"]))
    c3.metric("وصل به تلگرام", sum(1 for r in overview if r["telegram"]))
    c4.metric("پرسش‌های امروز", today_total)

    st.dataframe(
        [{"کاربر": r["username"], "نقش": "مدیر کل" if r["is_admin"] else "کاربر",
          "وضعیت": "فعال" if r["is_active"] else "غیرفعال",
          "امروز": f"{r['used_today']} / {limit_text(r['daily'])}" if not r["is_admin"] else f"{r['used_today']} / ∞",
          "۳۰ روز": f"{r['used_month']} / {limit_text(r['monthly'])}" if not r["is_admin"] else f"{r['used_month']} / ∞",
          "انقضا": r["expires_at"] or "—", "تلگرام": "✓" if r["telegram"] else "",
          "سازمان‌ها": r["organizations"]} for r in overview],
        hide_index=True, width="stretch",
    )

    if overview:
        st.markdown("### ویرایش یک کاربر")
        by_id = {r["id"]: r for r in overview}
        chosen = st.selectbox("کاربر", list(by_id), format_func=lambda i: by_id[i]["username"], key="edit_user")
        row = by_id[chosen]
        is_self = chosen == admin["id"]
        with st.container(border=True):
            st.markdown(f"**{row['username']}**" + ("  · مدیر کل" if row["is_admin"] else "")
                        + ("  · غیرفعال" if not row["is_active"] else ""))
            if row["is_admin"]:
                st.caption("مدیر کل سقف مصرف ندارد و به همهٔ سازمان‌ها دسترسی دارد.")
            else:
                m1, m2 = st.columns(2)
                m1.markdown("امروز" + ui_theme.usage_bar(row["used_today"], row["daily"]), unsafe_allow_html=True)
                m2.markdown("۳۰ روز اخیر" + ui_theme.usage_bar(row["used_month"], row["monthly"]), unsafe_allow_html=True)

            if not row["is_admin"]:
                with st.form(f"limits_{chosen}"):
                    st.markdown("**سقف مصرف** (۰ یعنی نامحدود)")
                    a, b = st.columns(2)
                    daily = a.number_input("پرسش در روز", min_value=0, max_value=100000, value=int(row["daily"]), step=1)
                    monthly = b.number_input("پرسش در ۳۰ روز", min_value=0, max_value=1000000,
                                             value=int(row["monthly"]), step=10)
                    has_expiry = st.checkbox("حساب تاریخ انقضا دارد", value=bool(row["expires_at"]))
                    expiry = st.date_input("آخرین روز اعتبار", value=date.fromisoformat(row["expires_at"])
                                           if row["expires_at"] else date.today() + timedelta(days=30))
                    w, t = st.columns(2)
                    web_ok = w.checkbox("استفادهٔ وب مجاز است", value=row["web_allowed"])
                    tg_ok = t.checkbox("استفادهٔ تلگرام مجاز است", value=row["telegram_allowed"])
                    if st.form_submit_button("ذخیرهٔ سقف‌ها", type="primary"):
                        try:
                            quota.set_limits(chosen, daily=int(daily), monthly=int(monthly),
                                             expires_at=expiry if has_expiry else None,
                                             web_allowed=web_ok, telegram_allowed=tg_ok)
                            audit.log_event("set_limits", username=admin["username"],
                                            detail=f"{row['username']}: {int(daily)}/{int(monthly)}")
                            st.success("ذخیره شد.")
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))

                if organizations:
                    current_roles = admin_tools.user_org_roles(chosen)
                    with st.form(f"orgs_{chosen}"):
                        st.markdown("**دسترسی به سازمان‌ها**")
                        picked = {}
                        for org in organizations:
                            options = list(ROLE_OPTIONS)
                            picked[org["id"]] = st.selectbox(
                                org["name"], options, index=options.index(current_roles.get(org["id"])),
                                format_func=ROLE_OPTIONS.get, key=f"role_{chosen}_{org['id']}")
                        if st.form_submit_button("ذخیرهٔ دسترسی‌ها"):
                            admin_tools.set_user_orgs(chosen, picked, actor=admin["username"])
                            st.success("ذخیره شد.")
                            st.rerun()
                else:
                    st.info("هنوز سازمانی ساخته نشده است؛ در برنامهٔ اصلی یک سازمان بساز.")

            st.markdown("**کارهای سریع**")
            q1, q2, q3, q4 = st.columns(4)
            if q1.button("✅ فعال کردن" if not row["is_active"] else "⛔ غیرفعال کردن", key=f"toggle_{chosen}",
                         disabled=is_self and row["is_active"]):
                try:
                    auth.set_user_active(chosen, not row["is_active"])
                    audit.log_event("enable_user" if not row["is_active"] else "disable_user",
                                    username=admin["username"], detail=row["username"])
                    st.rerun()
                except auth.AuthError as exc:
                    st.error(str(exc))
            if q2.button("🔑 رمز جدید", key=f"pw_{chosen}"):
                password = auth.generate_password()
                auth.set_password(chosen, password)
                audit.log_event("reset_password", username=admin["username"], detail=row["username"])
                add_notice(f"رمز جدید {row['username']}", [("رمز عبور (فقط همین یک‌بار نشان داده می‌شود)", password)])
                st.rerun()
            if q3.button("📲 کد اتصال تلگرام", key=f"code_{chosen}", disabled=not row["is_active"]):
                add_notice(f"کد اتصال تلگرام {row['username']}",
                           [("کد (۳۰ دقیقه اعتبار، یک‌بار مصرف)", telegram_links.create_link_code(chosen))],
                           "کاربر باید در گفت‌وگوی بات بفرستد: /start کد")
                st.rerun()
            if q4.button("🔌 جدا کردن تلگرام", key=f"unlink_{chosen}", disabled=not row["telegram"]):
                telegram_links.unlink_user(chosen)
                audit.log_event("telegram_unlink", username=admin["username"], detail=row["username"])
                st.rerun()

            if not is_self:
                with st.expander("خطرناک: ادمین کردن یا حذف کاربر"):
                    flip = "برداشتن مدیریت کل" if row["is_admin"] else "مدیر کل کردن"
                    if st.button(flip, key=f"admin_{chosen}"):
                        try:
                            auth.set_user_admin(chosen, not row["is_admin"])
                            audit.log_event("set_admin", username=admin["username"],
                                            detail=f"{row['username']}: {not row['is_admin']}")
                            st.rerun()
                        except auth.AuthError as exc:
                            st.error(str(exc))
                    sure = st.checkbox(f"مطمئنم؛ «{row['username']}» برای همیشه حذف شود", key=f"sure_{chosen}")
                    if st.button("🗑 حذف کاربر", key=f"delete_{chosen}", disabled=not sure):
                        try:
                            auth.delete_user(chosen)
                            audit.log_event("delete_user", username=admin["username"], detail=row["username"])
                            st.rerun()
                        except auth.AuthError as exc:
                            st.error(str(exc))


# ====================================================================== new user

with tab_new:
    st.markdown("### ساخت کاربر جدید")
    defaults = quota.default_limits()
    with st.form("new_user", clear_on_submit=False):
        n1, n2 = st.columns(2)
        new_name = n1.text_input("نام کاربری", placeholder="مثلاً sara")
        new_password = n2.text_input("رمز عبور", type="password", placeholder="خالی بگذار تا خودکار ساخته شود")
        l1, l2 = st.columns(2)
        new_daily = l1.number_input("سقف پرسش در روز (۰ = نامحدود)", min_value=0, max_value=100000,
                                    value=defaults["daily"], step=1)
        new_monthly = l2.number_input("سقف پرسش در ۳۰ روز (۰ = نامحدود)", min_value=0, max_value=1000000,
                                      value=defaults["monthly"], step=10)
        new_expiry_on = st.checkbox("تاریخ انقضا دارد")
        new_expiry = st.date_input("آخرین روز اعتبار", value=date.today() + timedelta(days=30))
        new_role = st.selectbox("نقش در سازمان‌های انتخاب‌شده", ["viewer", "editor", "admin"],
                                format_func=lambda r: ROLE_OPTIONS[r])
        new_orgs = st.multiselect("سازمان‌هایی که می‌تواند ببیند", list(org_names),
                                  format_func=org_names.get, default=list(org_names) if len(org_names) == 1 else [])
        make_code = st.checkbox("کد اتصال تلگرام هم ساخته شود", value=token_set)
        submitted = st.form_submit_button("ساخت کاربر", type="primary")
    if submitted:
        try:
            created = admin_tools.create_account(
                new_name, new_password or None, daily=int(new_daily), monthly=int(new_monthly),
                expires_at=new_expiry if new_expiry_on else None,
                organizations={org_id: new_role for org_id in new_orgs}, actor=admin["username"])
            items = [("نام کاربری", created["username"]), ("رمز عبور (فقط همین یک‌بار نشان داده می‌شود)", created["password"])]
            if make_code:
                items.append(("کد اتصال تلگرام (۳۰ دقیقه)", telegram_links.create_link_code(created["id"])))
            add_notice(f"کاربر «{created['username']}» ساخته شد", items,
                       "این اطلاعات را همین حالا برای کاربر بفرست؛ بعد از بستن، رمز دیگر دیده نمی‌شود.")
            st.rerun()
        except (auth.AuthError, ValueError) as exc:
            st.error(str(exc))


# ====================================================================== usage

with tab_usage:
    days = st.radio("بازه", [7, 14, 30], index=1, horizontal=True, format_func=lambda d: f"{d} روز اخیر", key="usage_days")
    series = quota.daily_counts_all(days)
    if sum(item["web"] + item["telegram"] + item["api"] for item in series) == 0:
        st.info("هنوز پرسشی در این بازه ثبت نشده است.")
    else:
        import pandas as pd

        st.markdown("**پرسش‌ها در هر روز**")
        frame = pd.DataFrame(series).set_index("date").rename(columns={"web": "وب", "telegram": "تلگرام", "api": "API"})
        st.bar_chart(frame, color=["#0f766e", "#2563eb", "#f59e0b"])
        usage = quota.usage_by_user(days)
        if usage:
            st.markdown("**مصرف هر کاربر**")
            table = sorted(usage.items(), key=lambda pair: pair[1]["period"], reverse=True)
            st.bar_chart(pd.DataFrame({"پرسش": {name: data["period"] for name, data in table}}),
                         color="#0f766e", horizontal=True)
    st.markdown("**آخرین پرسش‌ها**")
    recent = analytics.recent_questions_all(25)
    if recent:
        st.dataframe([{"زمان (UTC)": r["ts"], "کاربر": r["username"] or "", "کانال": r["channel"],
                       "سازمان": r["organization"] or "", "سؤال": r["question"],
                       "نتیجه": STATUS_FA.get(r["status"], r["status"])} for r in recent],
                     hide_index=True, width="stretch")
    st.caption("فقط پاسخ‌هایی که به کاربر رسیده‌اند از سقف کم می‌شوند؛ خطای مدل و سؤال نامعتبر رایگان است.")


# ====================================================================== bot

with tab_bot:
    st.markdown("### ربات تلگرام")
    if bot["running"]:
        link = f"https://t.me/{bot['username']}" if bot["username"] else ""
        st.success(f"ربات روشن است{(' — ' + link) if link else ''} (آخرین ضربان: {bot['last_seen']} UTC)")
    elif token_set:
        st.warning("توکن تنظیم شده ولی ربات اجرا نیست. فایل bot.bat را اجرا کن.")
    else:
        st.info("برای ساخت ربات: در تلگرام به @BotFather پیام بده، /newbot را بزن و توکن را اینجا بگذار.")

    with st.form("bot_settings"):
        token_value = st.text_input("توکن ربات", type="password",
                                    placeholder="تنظیم شده؛ برای تغییر توکن جدید را بنویس" if token_set else "123456789:AAE…")
        proxy_value = st.text_input("پروکسی HTTP (اختیاری)", value=os.getenv("TELEGRAM_PROXY", ""),
                                    placeholder="http://127.0.0.1:10809", help="اگر تلگرام مستقیم باز نمی‌شود.")
        base_value = st.text_input("آدرس جایگزین API (اختیاری)", value=os.getenv("TELEGRAM_API_BASE", ""),
                                   placeholder="https://…", help="برای وقتی که یک آینه (mirror) برای api.telegram.org داری.")
        remove_token = st.checkbox("توکن حذف شود", disabled=not token_set)
        if st.form_submit_button("ذخیرهٔ تنظیمات ربات", type="primary"):
            updates = {"TELEGRAM_PROXY": proxy_value, "TELEGRAM_API_BASE": base_value}
            if remove_token:
                updates["TELEGRAM_BOT_TOKEN"] = ""
            elif token_value.strip():
                updates["TELEGRAM_BOT_TOKEN"] = token_value
            try:
                changed = settings.update_env(ENV_PATH, updates)
                settings.apply_to_process(updates)
                if changed:
                    audit.log_event("change_bot_settings", username=admin["username"],
                                    detail=", ".join(k for k in changed if k != "TELEGRAM_BOT_TOKEN")
                                    + (" TOKEN" if "TELEGRAM_BOT_TOKEN" in changed else ""))
                    st.success("ذخیره شد. اگر ربات روشن است، یک بار ببند و دوباره bot.bat را اجرا کن.")
                else:
                    st.info("تغییری وجود نداشت.")
            except settings.SettingsError as exc:
                st.error(str(exc))

    if st.button("🔍 تست اتصال به تلگرام", disabled=not telegram_bot.bot_token()):
        with st.spinner("در حال اتصال…"):
            try:
                me = telegram_bot.TelegramAPI(telegram_bot.bot_token()).call("getMe", timeout=15)
                st.success(f"وصل شد: @{me.get('username')}")
            except telegram_bot.TelegramError as exc:
                st.error(str(exc))
                st.caption("اگر تلگرام بدون VPN باز نمی‌شود، پروکسی HTTP یا آدرس جایگزین را بالا بنویس.")

    st.markdown("### حساب‌های وصل‌شده")
    links = telegram_links.list_links()
    if links:
        st.dataframe([{"کاربر": item["username"], "یوزرنیم تلگرام": item["telegram_username"] or "",
                       "وصل شده در (UTC)": item["linked_at"]} for item in links], hide_index=True)
    else:
        st.caption("هنوز کسی وصل نشده است. در تب «کاربران» برای هر کاربر «کد اتصال تلگرام» بساز.")
    with st.expander("راهنمای دستورهای ربات"):
        st.markdown(
            "**کاربر:** `/start کد` اتصال · `/org` انتخاب سازمان · `/new` گفت‌وگوی جدید · `/docs` اسناد · "
            "`/me` مصرف من · ارسال فایل (برای ویرایشگرها) = افزودن سند\n\n"
            "**مدیر:** `/users` · `/adduser نام روزانه ماهانه` · `/limit نام روزانه ماهانه` · "
            "`/disable نام` · `/enable نام` · `/code نام` · `/stats`")


# ====================================================================== defaults

with tab_defaults:
    st.markdown("### مقدارهای پیش‌فرض")
    st.caption("این مقدارها در فرم «کاربر جدید» پیش‌فرض می‌شوند و برای کاربرانی که سقف جدا ندارند اعمال می‌شوند. "
               "تغییر همان لحظه در وب، ربات و API اثر می‌کند.")
    current_defaults = quota.default_limits()
    with st.form("defaults"):
        d1, d2 = st.columns(2)
        default_daily = d1.number_input("سقف روزانه (۰ = نامحدود)", min_value=0, max_value=100000,
                                        value=current_defaults["daily"], step=1)
        default_monthly = d2.number_input("سقف ۳۰ روز (۰ = نامحدود)", min_value=0, max_value=1000000,
                                          value=current_defaults["monthly"], step=10)
        if st.form_submit_button("ذخیرهٔ پیش‌فرض‌ها", type="primary"):
            try:
                quota.set_default_limits(int(default_daily), int(default_monthly))
                audit.log_event("change_defaults", username=admin["username"],
                                detail=f"{int(default_daily)}/{int(default_monthly)}")
                st.success("ذخیره شد.")
            except ValueError as exc:
                st.error(str(exc))
    st.markdown("### رویدادهای اخیر")
    events = audit.list_events(30)
    st.dataframe([{"زمان (UTC)": e["ts"], "کاربر": e["username"] or "", "رویداد": e["action"],
                   "جزئیات": e["detail"] or ""} for e in events], hide_index=True, width="stretch")
