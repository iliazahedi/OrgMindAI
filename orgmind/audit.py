"""Audit trail and answer feedback."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .database import database_connection, initialize_database

MAX_DETAIL_CHARS = 400


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_event(
    action: str,
    *,
    username: str | None = None,
    organization_id: str | None = None,
    detail: str | None = None,
    db_path: str | Path | None = None,
) -> None:
    """Record who did what. Never raises: auditing must not break the app."""
    try:
        initialize_database(db_path)
        with database_connection(db_path) as connection:
            connection.execute(
                "INSERT INTO audit_log(ts, username, organization_id, action, detail) "
                "VALUES (?, ?, ?, ?, ?)",
                (_now(), username, organization_id, action, (detail or "")[:MAX_DETAIL_CHARS] or None),
            )
    except Exception:  # pragma: no cover - defensive
        pass


def list_events(
    limit: int = 200,
    organization_id: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    initialize_database(db_path)
    sql = "SELECT ts, username, organization_id, action, detail FROM audit_log"
    params: list[Any] = []
    if organization_id:
        sql += " WHERE organization_id = ?"
        params.append(organization_id)
    sql += " ORDER BY id DESC LIMIT ?"
    params.append(max(1, min(int(limit), 2000)))
    with database_connection(db_path) as connection:
        rows = connection.execute(sql, params).fetchall()
    return [dict(row) for row in rows]


def save_feedback(
    organization_id: str,
    question: str,
    answer: str,
    rating: int,
    *,
    username: str | None = None,
    comment: str | None = None,
    source_ids: list[str] | None = None,
    db_path: str | Path | None = None,
) -> None:
    if rating not in (1, -1):
        raise ValueError("rating باید ۱ (خوب) یا -۱ (بد) باشد.")
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        connection.execute(
            "INSERT INTO feedback(ts, organization_id, username, question, answer, rating, comment, source_ids) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (_now(), organization_id, username, question, answer, rating, comment,
             json.dumps(source_ids or [])),
        )


def feedback_stats(organization_id: str, db_path: str | Path | None = None) -> dict[str, int]:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT rating, COUNT(*) AS n FROM feedback WHERE organization_id = ? GROUP BY rating",
            (organization_id,),
        ).fetchall()
    counts = {row["rating"]: row["n"] for row in rows}
    return {"good": counts.get(1, 0), "bad": counts.get(-1, 0)}


def bad_feedback_questions(organization_id: str, db_path: str | Path | None = None) -> list[str]:
    """Questions users rated badly: the best candidates for eval/questions.json."""
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT DISTINCT question FROM feedback WHERE organization_id = ? AND rating = -1 "
            "ORDER BY id DESC",
            (organization_id,),
        ).fetchall()
    return [row["question"] for row in rows]


def count_recent_events(
    action: str,
    username: str | None,
    seconds: int = 60,
    db_path: str | Path | None = None,
) -> int:
    """How many times ``username`` did ``action`` in the last ``seconds`` (for rate limits)."""
    initialize_database(db_path)
    cutoff = (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat(timespec="seconds")
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS n FROM audit_log WHERE action = ? AND username IS ? AND ts >= ?",
            (action, username, cutoff),
        ).fetchone()
    return row["n"]
