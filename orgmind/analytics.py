"""Usage analytics: what people ask, what the system could not answer, which documents matter.

Every question (web or API) is logged with its outcome. The log answers the questions a
manager asks when deciding what to improve:

* how many questions, how many were answered, how fast?
* which questions found nothing - i.e. which knowledge is missing from the documents?
* which documents are cited most?

Only the question text, outcome and document ids are stored (never the answer text).
"""
from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .database import database_connection, initialize_database
from .normalization import normalize_persian

MAX_QUESTION_CHARS = 500
GAP_STATUSES = ("no_evidence",)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _since(days: int) -> str:
    return (_now() - timedelta(days=max(1, days))).isoformat(timespec="seconds")


def normalize_question(question: str) -> str:
    text = re.sub(r"[?؟!.،,:؛]+", " ", normalize_persian(question or "").lower())
    return " ".join(text.split())


def log_qa(
    organization_id: str,
    question: str,
    result: dict[str, Any],
    *,
    username: str | None = None,
    cached: bool = False,
    latency_ms: int | None = None,
    channel: str = "web",
    db_path: str | Path | None = None,
) -> None:
    """Record one question and its outcome. Never raises: analytics must not break answers."""
    try:
        sources = result.get("sources") or []
        cited = (result.get("verification") or {}).get("cited") or []
        by_id = {s.get("source_id"): s.get("document_id") for s in sources}
        documents = [by_id[c] for c in cited if by_id.get(c)] or [s.get("document_id") for s in sources]
        documents = list(dict.fromkeys(d for d in documents if d))
        initialize_database(db_path)
        with database_connection(db_path) as connection:
            connection.execute(
                "INSERT INTO qa_log(ts, organization_id, username, question, status, confidence, cached, "
                "latency_ms, source_count, document_ids, warning_count, channel) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (_now().isoformat(timespec="seconds"), organization_id, username,
                 (question or "").strip()[:MAX_QUESTION_CHARS], result.get("status", "unknown"),
                 result.get("confidence"), 1 if cached else 0, latency_ms, len(sources),
                 json.dumps(documents), len(result.get("warnings") or []), channel),
            )
    except Exception:  # pragma: no cover - defensive
        pass


def _rows(organization_id: str, days: int, db_path: str | Path | None) -> list[Any]:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        return connection.execute(
            "SELECT * FROM qa_log WHERE organization_id = ? AND ts >= ? ORDER BY id",
            (organization_id, _since(days)),
        ).fetchall()


def summary(organization_id: str, days: int = 30, db_path: str | Path | None = None) -> dict[str, Any]:
    rows = _rows(organization_id, days, db_path)
    real = [r for r in rows if r["status"] != "invalid_question"]
    answered = [r for r in real if r["status"] == "answered"]
    fresh_latencies = [r["latency_ms"] for r in answered if not r["cached"] and r["latency_ms"] is not None]
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        feedback = connection.execute(
            "SELECT rating, COUNT(*) AS n FROM feedback WHERE organization_id = ? AND ts >= ? GROUP BY rating",
            (organization_id, _since(days)),
        ).fetchall()
    ratings = {r["rating"]: r["n"] for r in feedback}
    return {
        "days": days,
        "total": len(real),
        "answered": len(answered),
        "no_evidence": sum(1 for r in real if r["status"] == "no_evidence"),
        "ai_error": sum(1 for r in real if r["status"] == "ai_error"),
        "answer_rate": (len(answered) / len(real)) if real else None,
        "cached": sum(1 for r in real if r["cached"]),
        "cached_share": (sum(1 for r in real if r["cached"]) / len(real)) if real else None,
        "avg_latency_ms": (sum(fresh_latencies) / len(fresh_latencies)) if fresh_latencies else None,
        "low_confidence": sum(1 for r in answered if r["confidence"] == "low"),
        "with_warnings": sum(1 for r in answered if r["warning_count"]),
        "users": len({r["username"] for r in real if r["username"]}),
        "feedback_good": ratings.get(1, 0),
        "feedback_bad": ratings.get(-1, 0),
    }


def daily_counts(organization_id: str, days: int = 14, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """One row per day (zero days included), oldest first."""
    rows = _rows(organization_id, days, db_path)
    today = _now().date()
    buckets = {(today - timedelta(days=i)).isoformat(): [0, 0] for i in range(days - 1, -1, -1)}
    for row in rows:
        if row["status"] == "invalid_question":
            continue
        day = row["ts"][:10]
        if day in buckets:
            buckets[day][0] += 1
            buckets[day][1] += 1 if row["status"] == "answered" else 0
    return [{"date": d, "total": t, "answered": a, "unanswered": t - a} for d, (t, a) in buckets.items()]


def top_documents(
    organization_id: str, days: int = 30, limit: int = 8, db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    counts: Counter[str] = Counter()
    for row in _rows(organization_id, days, db_path):
        if row["status"] != "answered":
            continue
        try:
            counts.update(json.loads(row["document_ids"] or "[]"))
        except ValueError:
            continue
    if not counts:
        return []
    with database_connection(db_path) as connection:
        titles = {r["id"]: r["title"] for r in connection.execute(
            "SELECT id, title FROM documents WHERE organization_id = ?", (organization_id,))}
    return [{"document_id": doc_id, "title": titles[doc_id], "count": n}
            for doc_id, n in counts.most_common() if doc_id in titles][:limit]


def knowledge_gaps(
    organization_id: str, days: int = 30, limit: int = 15, db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """Questions the documents could not answer (or answered only with weak evidence),
    grouped by wording, most frequent first. These are the documents to add or improve."""
    groups: dict[str, dict[str, Any]] = {}
    for row in _rows(organization_id, days, db_path):
        weak = row["status"] in GAP_STATUSES or (row["status"] == "answered" and row["confidence"] == "low")
        if not weak:
            continue
        key = normalize_question(row["question"])
        if not key:
            continue
        group = groups.setdefault(key, {"question": row["question"], "count": 0, "last": row["ts"], "kinds": set()})
        group["count"] += 1
        group["last"] = max(group["last"], row["ts"])
        group["kinds"].add("پیدا نشد" if row["status"] == "no_evidence" else "شواهد ضعیف")
    ordered = sorted(groups.values(), key=lambda g: g["last"], reverse=True)       # newest first ...
    ordered.sort(key=lambda g: -g["count"])                                       # ... then most frequent (stable)
    return [{**g, "kinds": " / ".join(sorted(g["kinds"]))} for g in ordered][:limit]


def popular_questions(
    organization_id: str, limit: int = 5, days: int = 60, db_path: str | Path | None = None
) -> list[str]:
    """Most frequent questions that were answered: good suggestions for the question box."""
    groups: dict[str, list[Any]] = {}
    for row in _rows(organization_id, days, db_path):
        if row["status"] == "answered" and row["confidence"] != "low":
            groups.setdefault(normalize_question(row["question"]), []).append(row["question"])
    ranked = sorted(groups.items(), key=lambda item: -len(item[1]))
    return [questions[-1] for _, questions in ranked[:limit]]


def recent_questions(organization_id: str, limit: int = 10, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT ts, username, question, status, confidence, cached, latency_ms FROM qa_log "
            "WHERE organization_id = ? ORDER BY id DESC LIMIT ?", (organization_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def qa_to_csv(organization_id: str, days: int = 90, db_path: str | Path | None = None) -> str:
    """The question log as CSV (with BOM, so Excel shows Persian correctly)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["زمان (UTC)", "کاربر", "کانال", "سؤال", "نتیجه", "اطمینان", "از کش", "زمان پاسخ (ms)", "تعداد منبع", "هشدار"])
    for row in _rows(organization_id, days, db_path):
        writer.writerow([row["ts"], row["username"] or "", row["channel"], row["question"], row["status"],
                         row["confidence"] or "", "بله" if row["cached"] else "", row["latency_ms"] or "",
                         row["source_count"], row["warning_count"]])
    return "\ufeff" + buffer.getvalue()


def recent_questions_all(limit: int = 30, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """The latest questions over all organizations (for the admin panel)."""
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT q.ts, q.username, q.question, q.status, q.channel, q.cached, o.name AS organization "
            "FROM qa_log q LEFT JOIN organizations o ON o.id = q.organization_id ORDER BY q.id DESC LIMIT ?",
            (max(1, min(int(limit), 500)),),
        ).fetchall()
    return [dict(row) for row in rows]
