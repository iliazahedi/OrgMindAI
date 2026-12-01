"""Edit the safe subset of ``.env`` from the web interface.

Only a whitelist of keys can be changed (model, context size, retrieval switches, OCR, cache,
limits). Anything security-related (data directory, login switch, Ollama address) is
deliberately NOT editable here. Values are validated; the file is rewritten atomically with
a ``.env.bak`` copy, and comments and unrelated lines are preserved.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

import json


class SettingsError(ValueError):
    pass


# key -> (kind, minimum, maximum, default, needs restart, Persian label)
EDITABLE: dict[str, tuple[str, float | None, float | None, str, bool, str]] = {
    "OLLAMA_MODEL": ("model", None, None, "qwen3.5:4b", False, "مدل زبانی"),
    "OLLAMA_NUM_CTX": ("int", 1024, 131072, "4096", False, "پنجرهٔ متن مدل (توکن)"),
    "OLLAMA_TIMEOUT": ("int", 10, 3600, "300", False, "مهلت پاسخ مدل (ثانیه)"),
    "ORGMIND_EMBED_MODEL": ("model_or_empty", None, None, "", False, "مدل embedding (خالی = جست‌وجوی معنایی خاموش)"),
    "ORGMIND_QUERY_EXPANSION": ("bool", None, None, "1", False, "ریشه‌یابی سبک فارسی"),
    "ORGMIND_STRUCTURE_EXPANSION": ("bool", None, None, "1", False, "جست‌وجوی ساختاری (ماده، ادامه، ارجاع)"),
    "ORGMIND_CACHE_TTL_HOURS": ("float", 0, 8760, "168", False, "مدت نگه‌داری کش (ساعت؛ ۰ = بدون کش)"),
    "ORGMIND_MIN_COVERAGE": ("float", 0, 1, "0", True, "حداقل پوشش واژه‌ها (۰ = خاموش)"),
    "ORGMIND_MAX_CONTEXT_CHARS": ("int", 500, 60000, "4000", True, "سقف متن بازیابی‌شده (نویسه)"),
    "ORGMIND_CHARS_PER_TOKEN": ("float", 0.5, 6, "1.6", True, "نویسه به ازای هر توکن"),
    "ORGMIND_ASK_LIMIT_PER_MINUTE": ("int", 0, 1000, "30", True, "سقف پرسش در دقیقه (۰ = نامحدود)"),
    "ORGMIND_SESSION_MINUTES": ("float", 0, 10080, "480", True, "خروج خودکار در بی‌فعالیتی (دقیقه)"),
    "ORGMIND_OCR_WORKERS": ("int", 1, 16, "1", True, "OCR موازی (تعداد صفحهٔ هم‌زمان)"),
    "ORGMIND_OCR_SCALE": ("float", 1, 4, "2", True, "وضوح تصویر OCR"),
    "ORGMIND_OCR_PREPROCESS": ("bool", None, None, "1", True, "پیش‌پردازش تصویر پیش از OCR"),
    "ORGMIND_OCR_MAX_PAGES": ("int", 0, 5000, "300", True, "سقف صفحه‌های OCR برای هر فایل"),
}
# Telegram bot settings. Kept apart from EDITABLE so the secret token never shows up in the
# generic settings form; the admin panel edits them through update_env().
BOT_SETTINGS: dict[str, tuple[str, str]] = {
    "TELEGRAM_BOT_TOKEN": ("token", "توکن بات تلگرام"),
    "TELEGRAM_PROXY": ("url_or_empty", "پروکسی HTTP برای تلگرام (اختیاری)"),
    "TELEGRAM_API_BASE": ("url_or_empty", "آدرس جایگزین API تلگرام (اختیاری)"),
}
_TOKEN = re.compile(r"^\d{5,15}:[A-Za-z0-9_\-]{30,60}$")
_URL = re.compile(r"^https?://[^\s]+$")
_MODEL = re.compile(r"^[\w.\-:/@]{1,100}$")
_ASSIGNMENT = re.compile(r"^\s*(?P<commented>#\s*)?(?P<key>[A-Z][A-Z0-9_]*)\s*=\s*(?P<value>.*?)\s*$")


def validate(key: str, value: Any) -> str:
    """Return the normalized string to write for ``key``, or raise SettingsError."""
    if key in BOT_SETTINGS:
        kind, label = BOT_SETTINGS[key]
        text = str(value if value is not None else "").strip()
        if "\n" in text or "\r" in text or " " in text:
            raise SettingsError(f"«{label}» نباید فاصله یا چند خط داشته باشد.")
        if not text:
            return ""
        if kind == "token" and not _TOKEN.match(text):
            raise SettingsError("شکل توکن درست نیست؛ باید مثل 123456789:AAE... باشد (از @BotFather).")
        if kind == "url_or_empty" and not _URL.match(text):
            raise SettingsError(f"«{label}» باید با http:// یا https:// شروع شود.")
        return text
    if key not in EDITABLE:
        raise SettingsError(f"تنظیم «{key}» از این راه قابل تغییر نیست.")
    kind, low, high, _default, _restart, label = EDITABLE[key]
    text = str(value if value is not None else "").strip()
    if "\n" in text or "\r" in text:
        raise SettingsError(f"«{label}» نباید چند خطی باشد.")
    if kind == "bool":
        lowered = text.lower()
        if lowered in {"1", "true", "yes", "on", "روشن"}:
            return "1"
        if lowered in {"0", "false", "no", "off", "خاموش"}:
            return "0"
        raise SettingsError(f"«{label}» باید روشن یا خاموش باشد.")
    if kind in {"model", "model_or_empty"}:
        if not text and kind == "model_or_empty":
            return ""
        if not _MODEL.match(text):
            raise SettingsError(f"نام مدل «{label}» نامعتبر است (فقط حرف لاتین، عدد و . - : / @).")
        return text
    try:
        number = int(text) if kind == "int" else float(text)
    except ValueError as exc:
        raise SettingsError(f"«{label}» باید عدد باشد.") from exc
    if (low is not None and number < low) or (high is not None and number > high):
        raise SettingsError(f"«{label}» باید بین {low:g} و {high:g} باشد.")
    return str(number)


def current_values() -> dict[str, str]:
    """Effective value of every editable key (environment, else the built-in default)."""
    return {key: os.getenv(key, spec[3]) for key, spec in EDITABLE.items()}


def read_env(path: str | Path) -> dict[str, str]:
    """Active ``KEY=VALUE`` lines of a .env file (commented lines are ignored)."""
    values: dict[str, str] = {}
    file = Path(path)
    if not file.exists():
        return values
    for line in file.read_text(encoding="utf-8").splitlines():
        match = _ASSIGNMENT.match(line)
        if match and not match["commented"]:
            values[match["key"]] = match["value"]
    return values


def update_env(path: str | Path, updates: dict[str, Any]) -> list[str]:
    """Validate and write ``updates`` into the .env file; returns the keys that changed.

    A commented template line (``# KEY=...``) is activated in place; unknown keys are appended.
    The old file is kept as ``.env.bak``.
    """
    clean = {key: validate(key, value) for key, value in updates.items()}
    file = Path(path)
    lines = file.read_text(encoding="utf-8").splitlines() if file.exists() else []
    current = read_env(file)
    # an empty optional bot setting that is not in the file yet is not a change (no «KEY=» lines)
    changed = [key for key, value in clean.items()
               if current.get(key) != value and not (value == "" and key in BOT_SETTINGS and key not in current)]
    if not changed:
        return []

    pending = {key: clean[key] for key in changed}
    out: list[str] = []
    placed: set[str] = set()
    commented_at: dict[str, int] = {}
    for line in lines:
        match = _ASSIGNMENT.match(line)
        if match and match["key"] in pending:
            key = match["key"]
            if not match["commented"]:
                if key not in placed:
                    out.append(f"{key}={pending[key]}")
                    placed.add(key)
                continue                       # drop duplicate active definitions
            commented_at.setdefault(key, len(out))
        out.append(line)
    # activate the first commented template line, otherwise append
    inserted = 0
    for key in changed:
        if key in placed:
            continue
        if key in commented_at:
            out.insert(commented_at[key] + 1 + inserted, f"{key}={pending[key]}")
            inserted += 1
        else:
            if out and out[-1].strip():
                out.append("")
            out.append(f"{key}={pending[key]}")
    if file.exists():
        file.with_name(file.name + ".bak").write_text(file.read_text(encoding="utf-8"), encoding="utf-8")
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False, dir=file.parent or ".", suffix=".tmp")
    try:
        with handle:
            handle.write("\n".join(out) + "\n")
        os.replace(handle.name, file)
    finally:
        if os.path.exists(handle.name):
            os.unlink(handle.name)
    return changed


def apply_to_process(updates: dict[str, Any]) -> list[str]:
    """Make validated changes effective now (for settings that are read at call time).

    Returns the keys that only take effect after a restart.
    """
    needs_restart = []
    for key, value in updates.items():
        normalized = validate(key, value)
        if normalized == "":
            os.environ.pop(key, None)
        else:
            os.environ[key] = normalized
        if key in BOT_SETTINGS or EDITABLE[key][4]:
            needs_restart.append(key)
    return needs_restart


def installed_models(timeout: float = 3.0) -> list[str]:
    """Names of the models installed in Ollama (empty list if Ollama is not reachable)."""
    from .llm import get_base_url

    try:
        with urlopen(Request(get_base_url() + "/api/tags"), timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError, ValueError, OSError):
        return []
    return sorted(m.get("name", "") for m in data.get("models", []) if m.get("name"))
