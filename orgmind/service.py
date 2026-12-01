"""One place for «a user asks a question», shared by the web interface, the REST API and the Telegram bot.

``begin_ask`` runs every check (account active, access to the organization, channel,
expiry, daily/monthly quota, per-minute rate limit) and records the ask event.
``finish_ask`` writes the analytics row. ``ask`` does both around a complete, non-streaming
answer (cache included). The web interface streams the model output itself, so it calls
``begin_ask`` / ``finish_ask`` directly.
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from . import analytics, audit, auth, cache, quota
from .answerer import answer_question


class AskDenied(Exception):
    """The question was not allowed. ``code`` is machine readable, ``message`` is Persian."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def rate_limit_per_minute() -> int:
    try:
        return max(0, int(os.getenv("ORGMIND_ASK_LIMIT_PER_MINUTE", "30")))
    except ValueError:
        return 30


def actor_name(user: dict[str, Any], channel: str) -> str:
    """Name written to the audit trail and the question log."""
    return f"api:{user['username']}" if channel == "api" else user["username"]


def begin_ask(
    user: dict[str, Any], organization_id: str, question: str = "", *, channel: str = "web",
    rate_limit: int | None = None, db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Check everything and log the ask event. Returns the user's quota status; raises AskDenied."""
    if user.get("id") is not None:
        fresh = auth.get_user(user["id"], db_path)
        if fresh is None or not fresh["is_active"]:
            raise AskDenied("inactive", "این حساب غیرفعال یا حذف شده است.")
        user = {**user, "is_admin": bool(fresh["is_admin"]), "username": fresh["username"]}
        if not auth.has_role(user, organization_id, "viewer", db_path):
            raise AskDenied("forbidden", "به این سازمان دسترسی نداری.")
    try:
        info = quota.check(user, channel, db_path)
    except quota.QuotaError as exc:
        raise AskDenied(exc.code, exc.message) from exc

    name = actor_name(user, channel)
    limit = rate_limit_per_minute() if rate_limit is None else rate_limit
    if limit and audit.count_recent_events("ask", name, 60, db_path) >= limit:
        raise AskDenied("rate", "تعداد پرسش‌ها در یک دقیقه از حد مجاز بیشتر شد؛ کمی صبر کن.")
    audit.log_event("ask", username=name, organization_id=organization_id, detail=question, db_path=db_path)
    return info


def finish_ask(
    user: dict[str, Any], organization_id: str, question: str, result: dict[str, Any], *,
    channel: str = "web", cached: bool = False, started_at: float | None = None,
    db_path: str | Path | None = None,
) -> None:
    latency = int((time.perf_counter() - started_at) * 1000) if started_at is not None else None
    analytics.log_qa(organization_id, question, result, username=actor_name(user, channel),
                     cached=cached, latency_ms=latency, channel=channel, db_path=db_path)


def ask(
    user: dict[str, Any], organization_id: str, question: str, *, history: list[dict[str, str]] | None = None,
    include_inactive: bool = False, use_cache: bool = True, channel: str = "web",
    rate_limit: int | None = None, db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Full flow for one question; returns the answer dict plus ``cached`` and ``quota``."""
    begin_ask(user, organization_id, question, channel=channel, rate_limit=rate_limit, db_path=db_path)
    started = time.perf_counter()
    stand_alone = not history
    result: dict[str, Any] | None = None
    cached = False
    if use_cache and stand_alone:
        hit = cache.get_cached(organization_id, question, include_inactive, db_path=db_path)
        if hit:
            result, cached = hit["result"], True
    if result is None:
        extra = {"db_path": db_path} if db_path is not None else {}
        result = answer_question(organization_id, question, history=history,
                                 include_inactive=include_inactive, **extra)
        if stand_alone and result.get("status") == "answered":
            cache.put_cached(organization_id, question, result, include_inactive, db_path=db_path)
    finish_ask(user, organization_id, question, result, channel=channel, cached=cached,
               started_at=started, db_path=db_path)
    return {**result, "cached": cached, "quota": quota.status(user, db_path)}
