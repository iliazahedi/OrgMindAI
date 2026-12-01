"""Combine lexical (FTS5) and semantic (embedding) results."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .database import _coverage, query_terms

RRF_K = 60


def fuse_rrf(
    lexical: list[dict[str, Any]],
    semantic: list[dict[str, Any]],
    limit: int,
    question: str = "",
) -> list[dict[str, Any]]:
    """Reciprocal Rank Fusion: robust way to merge two rankings without tuning scores."""
    scores: dict[int, float] = {}
    items: dict[int, dict[str, Any]] = {}
    for ranking in (lexical, semantic):
        for position, item in enumerate(ranking, start=1):
            chunk_id = item["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + position)
            merged = items.setdefault(chunk_id, dict(item))
            for key, value in item.items():
                merged.setdefault(key, value)
    phrases, tokens = query_terms(question) if question else ([], [])
    fused = []
    for chunk_id in sorted(scores, key=lambda cid: -scores[cid])[:limit]:
        item = items[chunk_id]
        item["fusion_score"] = scores[chunk_id]
        if "coverage" not in item:
            item["coverage"] = _coverage(phrases, tokens, item["content"], item.get("section_label"))
        fused.append(item)
    return fused


def hybrid_merge(
    organization_id: str,
    question: str,
    lexical_hits: list[dict[str, Any]],
    limit: int,
    db_path: str | Path | None = None,
    *,
    embedder=None,
    include_inactive: bool = False,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Add semantic hits to the lexical ones. Never fails the question: if the
    embedding service is down the lexical result is returned with a warning."""
    from .embeddings import semantic_search

    try:
        semantic = semantic_search(
            organization_id, question, limit=limit * 3, db_path=db_path,
            include_inactive=include_inactive, embedder=embedder,
        )
    except Exception as exc:
        return lexical_hits[:limit], [f"جست‌وجوی معنایی در دسترس نبود؛ فقط جست‌وجوی واژگانی انجام شد ({exc})."]
    if not semantic:
        return lexical_hits[:limit], []
    return fuse_rrf(lexical_hits, semantic, limit, question), []
