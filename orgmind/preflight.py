"""Pre-flight check before a demo: is everything really ready?

Runs the same path a user takes - health, sample data, a real question through the real
model - and reports each step with timing, so surprises happen at your desk, not on stage.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

from . import demo
from .answerer import answer_question
from .database import list_documents
from .health import check_ollama, check_storage

DEFAULT_QUESTION = demo.SUGGESTED_QUESTIONS[0]


def _step(name: str, ok: bool | None, detail: str, seconds: float = 0.0) -> dict[str, Any]:
    return {"name": name, "ok": ok, "detail": detail, "seconds": round(seconds, 2)}


def run_preflight(
    question: str = DEFAULT_QUESTION,
    *,
    db_path: str | Path | None = None,
    storage_dir: str | Path | None = None,
    ask: Callable[..., dict[str, Any]] = answer_question,
    slow_seconds: float = 90.0,
) -> list[dict[str, Any]]:
    """Return a list of steps ``{name, ok, detail, seconds}``; stops early if the model is unreachable."""
    steps: list[dict[str, Any]] = []

    started = time.perf_counter()
    ollama = check_ollama()
    model_ok = all(c["ok"] is not False for c in ollama)
    steps.append(_step("Ollama و مدل‌ها", model_ok, "؛ ".join(c["detail"] for c in ollama), time.perf_counter() - started))
    if not model_ok:
        return steps

    started = time.perf_counter()
    storage = check_storage(db_path)
    steps.append(_step("پایگاه داده و دیسک", all(c["ok"] is not False for c in storage),
                       "؛ ".join(c["detail"] for c in storage), time.perf_counter() - started))

    started = time.perf_counter()
    loaded = demo.load_demo(db_path, storage_dir)
    active = [d for d in list_documents(loaded["organization_id"], db_path) if d["legal_status"] == "active"]
    steps.append(_step("داده نمونه", len(active) >= 2,
                       f"{loaded['total_documents']} سند، {len(active)} سند معتبر "
                       f"({loaded['created']} جدید، {loaded['skipped']} از قبل موجود)", time.perf_counter() - started))

    started = time.perf_counter()
    result = ask(loaded["organization_id"], question, **({"db_path": db_path} if db_path is not None else {}))
    elapsed = time.perf_counter() - started
    status = result.get("status")
    cited = (result.get("verification") or {}).get("cited") or []
    ok = status == "answered" and bool(cited) and not (result.get("verification") or {}).get("unknown_citations")
    detail = f"نتیجه: {status}"
    if status == "answered":
        detail += f"، ارجاع به {len(cited)} منبع، اطمینان {result.get('confidence')}"
    elif result.get("error"):
        detail += f" — {result['error']}"
    steps.append(_step("پرسش و پاسخ واقعی", ok, detail, elapsed))
    steps.append(_step("سرعت پاسخ", elapsed <= slow_seconds,
                       f"{elapsed:.1f} ثانیه" + ("" if elapsed <= slow_seconds
                                                  else " — برای ارائه کند است؛ مدل کوچک‌تر یا کش را در نظر بگیر")))
    return steps
