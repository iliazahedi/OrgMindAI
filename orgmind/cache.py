"""Answer cache: the same question on the same documents is not sent to the model twice.

A local model can take a minute per answer, and people repeat questions. The cache key
contains a fingerprint of the organization's documents (ids, hashes, titles, legal status,
versions), so uploading, editing or deleting a document invalidates every cached answer
automatically. Only successful answers to stand-alone questions (no chat history) are stored.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .database import database_connection, initialize_database
from .normalization import normalize_persian

MAX_ENTRIES_PER_ORG = 2000


def ttl_hours() -> float:
    try:
        return float(os.getenv("ORGMIND_CACHE_TTL_HOURS", "168"))
    except ValueError:
        return 168.0


def is_enabled() -> bool:
    return ttl_hours() > 0


def _now() -> datetime:
    return datetime.now(timezone.utc)


def corpus_fingerprint(organization_id: str, db_path: str | Path | None = None) -> str:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT id, sha256, title, legal_status, version FROM documents "
            "WHERE organization_id = ? ORDER BY id",
            (organization_id,),
        ).fetchall()
    digest = hashlib.sha256()
    for row in rows:
        digest.update("|".join(str(row[k]) for k in row.keys()).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _normalize_question(question: str) -> str:
    text = normalize_persian(question).lower()
    text = re.sub(r"[?؟!.،,:؛]+", " ", text)
    return " ".join(text.split())


def make_key(
    organization_id: str, question: str, include_inactive: bool,
    db_path: str | Path | None = None,
) -> str:
    from .llm import get_model

    parts = [
        organization_id, _normalize_question(question), "1" if include_inactive else "0",
        get_model(), os.getenv("ORGMIND_EMBED_MODEL", ""),
        os.getenv("ORGMIND_QUERY_EXPANSION", "1"), os.getenv("ORGMIND_STRUCTURE_EXPANSION", "1"),
        os.getenv("ORGMIND_MIN_COVERAGE", "0"), corpus_fingerprint(organization_id, db_path),
    ]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def get_cached(
    organization_id: str, question: str, include_inactive: bool = False,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return ``{"result", "created_at", "hits"}`` for a fresh cached answer, else None."""
    if not is_enabled():
        return None
    key = make_key(organization_id, question, include_inactive, db_path)
    cutoff = (_now() - timedelta(hours=ttl_hours())).isoformat(timespec="seconds")
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT payload, created_at, hits FROM answer_cache WHERE key = ? AND created_at >= ?",
            (key, cutoff),
        ).fetchone()
        if row is None:
            return None
        connection.execute("UPDATE answer_cache SET hits = hits + 1 WHERE key = ?", (key,))
    return {"result": json.loads(row["payload"]), "created_at": row["created_at"], "hits": row["hits"] + 1}


def put_cached(
    organization_id: str, question: str, result: dict[str, Any],
    include_inactive: bool = False, db_path: str | Path | None = None,
) -> bool:
    """Store a successful answer; returns False when it is not cacheable."""
    if not is_enabled() or result.get("status") != "answered":
        return False
    key = make_key(organization_id, question, include_inactive, db_path)
    with database_connection(db_path) as connection:
        connection.execute(
            "INSERT OR REPLACE INTO answer_cache(key, organization_id, question, payload, created_at, hits) "
            "VALUES (?, ?, ?, ?, ?, 0)",
            (key, organization_id, question.strip(),
             json.dumps(result, ensure_ascii=False), _now().isoformat(timespec="seconds")),
        )
        connection.execute(
            "DELETE FROM answer_cache WHERE organization_id = ? AND key NOT IN ("
            "SELECT key FROM answer_cache WHERE organization_id = ? ORDER BY created_at DESC LIMIT ?)",
            (organization_id, organization_id, MAX_ENTRIES_PER_ORG),
        )
    return True


def clear_cache(organization_id: str | None = None, db_path: str | Path | None = None) -> int:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        if organization_id:
            cursor = connection.execute("DELETE FROM answer_cache WHERE organization_id = ?", (organization_id,))
        else:
            cursor = connection.execute("DELETE FROM answer_cache")
        return cursor.rowcount


def cache_stats(organization_id: str, db_path: str | Path | None = None) -> dict[str, int]:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT COUNT(*) AS entries, COALESCE(SUM(hits), 0) AS hits FROM answer_cache "
            "WHERE organization_id = ?", (organization_id,),
        ).fetchone()
    return {"entries": row["entries"], "hits": row["hits"]}
