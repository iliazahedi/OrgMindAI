
import os
import json

from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

from dotenv import load_dotenv


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

ENV_FILE = BASE_DIR / ".env"

load_dotenv(
    dotenv_path=ENV_FILE,
    override=False
)


# ==================================================
# 2. LOCAL AI SETTINGS
# ==================================================

def get_provider():

    return os.getenv(
        "AI_PROVIDER",
        "ollama"
    ).strip().lower()


def get_base_url():

    return os.getenv(
        "OLLAMA_BASE_URL",
        "http://127.0.0.1:11434"
    ).strip().rstrip("/")


def get_model():

    return os.getenv(
        "OLLAMA_MODEL",
        "qwen3.5:4b"
    ).strip()


def _int_env(name, default, minimum, maximum):

    try:
        value = int(os.getenv(name, str(default)).strip())
    except ValueError:
        return default

    return max(minimum, min(maximum, value))


def get_num_ctx():
    """Context window sent to Ollama (tokens). Persian text is token-hungry."""

    return _int_env("OLLAMA_NUM_CTX", 4096, 512, 131072)


def get_timeout():

    return _int_env("OLLAMA_TIMEOUT", 300, 5, 3600)


def is_ai_configured():

    return (
        get_provider() == "ollama"
        and bool(get_base_url())
        and bool(get_model())
    )


# ==================================================
# 3. CONFIGURATION REPORT
# ==================================================

def get_configuration_report():

    return {

        "provider": get_provider(),

        "base_url": get_base_url(),

        "model": get_model(),

        "num_ctx": get_num_ctx(),

        "timeout_seconds": get_timeout(),

        "api_key_required": False,

        "env_file_exists": ENV_FILE.is_file()

    }


# ==================================================
# 4. GENERATE AI RESPONSE
# ==================================================

def generate_text(
    instructions,
    input_text,
    max_output_tokens=1200
):

    if not isinstance(instructions, str):
        raise ValueError("دستورالعمل مدل باید متن باشد.")

    if not instructions.strip():
        raise ValueError("دستورالعمل مدل نمی‌تواند خالی باشد.")

    if not isinstance(input_text, str):
        raise ValueError("ورودی مدل باید متن باشد.")

    if not input_text.strip():
        raise ValueError("ورودی مدل نمی‌تواند خالی باشد.")

    if not 1 <= max_output_tokens <= 4000:
        raise ValueError("سقف توکن خروجی نامعتبر است (۱ تا ۴۰۰۰).")

    if get_provider() != "ollama":
        raise RuntimeError("فراهم‌کنندهٔ هوش مصنوعی پشتیبانی نمی‌شود؛ AI_PROVIDER باید ollama باشد.")

    # ----------------------------------------------
    # REQUEST DATA
    # ----------------------------------------------

    payload = {

        "model": get_model(),

        "messages": [

            {
                "role": "system",
                "content": instructions
            },

            {
                "role": "user",
                "content": input_text
            }

        ],

        # Disable thinking to reserve tokens for answer
        "think": False,

        # Return complete response at once
        "stream": False,

        "options": {
            "temperature": 0.2,
            "num_predict": max_output_tokens,
            "num_ctx": get_num_ctx()
        },

        "keep_alive": "5m"

    }

    request_url = get_base_url() + "/api/chat"

    request_data = json.dumps(
        payload,
        ensure_ascii=False
    ).encode("utf-8")

    request = Request(

        request_url,

        data=request_data,

        headers={
            "Content-Type": "application/json"
        },

        method="POST"

    )

    # ----------------------------------------------
    # SEND REQUEST
    # ----------------------------------------------

    try:

        with urlopen(
                request,
                timeout=get_timeout()
        ) as response:
            raw_data = response.read().decode("utf-8")

        result = json.loads(raw_data)

        message = result.get("message") or {}

        content = message.get("content") or ""

        thinking = message.get("thinking") or ""

        # ------------------------------------------
        # CHECK RESPONSE
        # ------------------------------------------

        if not content.strip():

            if thinking.strip():

                raise RuntimeError(
                    "مدل فقط «تفکر» برگرداند و پاسخ نهایی نداد. "
                    "نسخه Ollama و تنظیم thinking مدل را بررسی کن."
                )

            raise RuntimeError(
                "مدل محلی پاسخ خالی برگرداند. "
                "نام مدل و گزارش‌های Ollama را بررسی کن."
            )

        return content.strip()

    # ----------------------------------------------
    # HTTP ERRORS
    # ----------------------------------------------

    except HTTPError as error:

        try:

            error_body = error.read().decode("utf-8")

        except Exception:

            error_body = "No error details available."

        hint = ""
        if error.code == 404:
            hint = f"\nاحتمالاً مدل «{get_model()}» نصب نشده است: ollama pull {get_model()}"
        raise RuntimeError(
            f"خطای HTTP از Ollama: {error.code}\n"
            f"جزئیات: {error_body[:1500]}{hint}"
        ) from error

    # ----------------------------------------------
    # CONNECTION ERRORS
    # ----------------------------------------------

    except URLError as error:

        if isinstance(getattr(error, "reason", None), TimeoutError):
            raise RuntimeError(
                "مهلت اتصال به Ollama تمام شد. آدرس OLLAMA_BASE_URL را بررسی کن."
            ) from error

        raise RuntimeError(
            "اتصال به Ollama برقرار نشد. مطمئن شو Ollama در حال اجراست:\n"
            + request_url
        ) from error

    except TimeoutError as error:

        raise RuntimeError(
            "مهلت پاسخ Ollama تمام شد. مدل برای این سخت‌افزار سنگین است؛ "
            "مدل کوچک‌تری انتخاب کن یا OLLAMA_TIMEOUT را بیشتر کن."
        ) from error

    except json.JSONDecodeError as error:

        raise RuntimeError(
            "Ollama پاسخ JSON نامعتبر برگرداند."
        ) from error


# ==================================================
# 4b. STREAMING RESPONSE
# ==================================================

def stream_text(
    instructions,
    input_text,
    max_output_tokens=1200
):
    """Yield the answer piece by piece as Ollama produces it."""

    if not isinstance(instructions, str) or not instructions.strip():
        raise ValueError("دستورالعمل مدل نمی‌تواند خالی باشد.")

    if not isinstance(input_text, str) or not input_text.strip():
        raise ValueError("ورودی مدل نمی‌تواند خالی باشد.")

    if not 1 <= max_output_tokens <= 4000:
        raise ValueError("سقف توکن خروجی نامعتبر است (۱ تا ۴۰۰۰).")

    if get_provider() != "ollama":
        raise RuntimeError("فراهم‌کنندهٔ هوش مصنوعی پشتیبانی نمی‌شود؛ AI_PROVIDER باید ollama باشد.")

    payload = {
        "model": get_model(),
        "messages": [
            {"role": "system", "content": instructions},
            {"role": "user", "content": input_text},
        ],
        "think": False,
        "stream": True,
        "options": {
            "temperature": 0.2,
            "num_predict": max_output_tokens,
            "num_ctx": get_num_ctx(),
        },
        "keep_alive": "5m",
    }

    request_url = get_base_url() + "/api/chat"

    request = Request(
        request_url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    produced = False

    try:
        with urlopen(request, timeout=get_timeout()) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                data = json.loads(line)
                if data.get("error"):
                    raise RuntimeError(f"خطای Ollama: {data['error']}")
                piece = (data.get("message") or {}).get("content") or ""
                if piece:
                    produced = True
                    yield piece
                if data.get("done"):
                    break
    except HTTPError as error:
        raise RuntimeError(f"خطای HTTP از Ollama: {error.code}") from error
    except URLError as error:
        raise RuntimeError(
            "اتصال به Ollama برقرار نشد. مطمئن شو Ollama در حال اجراست:\n" + request_url
        ) from error
    except TimeoutError as error:
        raise RuntimeError("مهلت پاسخ Ollama تمام شد.") from error
    except json.JSONDecodeError as error:
        raise RuntimeError("Ollama پاسخ JSON نامعتبر برگرداند.") from error

    if not produced:
        raise RuntimeError("مدل محلی پاسخ خالی برگرداند. نام مدل و گزارش‌های Ollama را بررسی کن.")


# ==================================================
# 5. TEST LOCAL AI CONNECTION
# ==================================================

def test_connection():

    return generate_text(

        instructions=(
            "تو دستیار فارسی OrgMind AI هستی. "
            "کوتاه، دقیق و فقط به زبان فارسی پاسخ بده."
        ),

        input_text=(
            "اگر اتصال موفق است، "
            "دقیقاً بنویس: اتصال هوش مصنوعی محلی موفق است."
        ),

        max_output_tokens=150

    )
