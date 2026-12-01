"""Measure retrieval quality, compare retrieval strategies, and build starter questions.

``scripts/evaluate.py`` and ``scripts/make_eval.py`` are thin wrappers around this module,
which keeps the logic testable.
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .database import database_connection, initialize_database, query_terms, search_chunks
from .normalization import normalize_persian

Retriever = Callable[[str], list[dict[str, Any]]]


def matches(chunk: dict, expect: dict) -> bool:
    """Does a retrieved chunk satisfy every key of ``expect``? (see scripts/evaluate.py)"""
    if "title_contains" in expect:
        if normalize_persian(expect["title_contains"]) not in normalize_persian(chunk["title"]):
            return False
    if "page" in expect:
        wanted = expect["page"] if isinstance(expect["page"], list) else [expect["page"]]
        if chunk.get("page_number") not in wanted:
            return False
    if "section_contains" in expect:
        if normalize_persian(expect["section_contains"]) not in normalize_persian(chunk.get("section_label") or ""):
            return False
    if "text_contains" in expect:
        if normalize_persian(expect["text_contains"]) not in normalize_persian(chunk["content"]):
            return False
    return True


def evaluate_questions(
    questions: list[dict[str, Any]], retrieve: Retriever, k: int = 5
) -> dict[str, Any]:
    """Run every question through ``retrieve`` and compute hit@1, hit@3, hit@k and MRR."""
    ranks: list[int | None] = []
    details = []
    for item in questions:
        results = retrieve(item["question"])[:k]
        rank = next((i for i, c in enumerate(results, 1) if matches(c, item["expect"])), None)
        ranks.append(rank)
        details.append({"question": item["question"], "rank": rank, "results": results})
    n = len(ranks)
    if n == 0:
        return {"questions": 0, "hit@1": 0.0, "hit@3": 0.0, f"hit@{k}": 0.0, "mrr": 0.0, "details": []}
    return {
        "questions": n,
        "hit@1": sum(1 for r in ranks if r and r <= 1) / n,
        "hit@3": sum(1 for r in ranks if r and r <= 3) / n,
        f"hit@{k}": sum(1 for r in ranks if r and r <= k) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
        "details": details,
    }


def build_retrievers(
    organization_id: str, *, k: int = 5, db_path: str | Path | None = None, embedder=None,
) -> dict[str, Retriever]:
    """Named retrieval strategies, from the plainest to the most complete.

    * ``exact``     – whole words only (the behaviour of OrgMind 0.2)
    * ``stem``      – adds light Persian stems (default lexical search)
    * ``structure`` – ``stem`` + whole articles, continuations, cited articles
    * ``hybrid``    – ``structure`` + semantic search (only if ORGMIND_EMBED_MODEL is set)
    """
    from . import embeddings
    from .retrieval import hybrid_merge
    from .structure import expand_hits

    def exact(q):
        return search_chunks(organization_id, q, limit=k, db_path=db_path, expand=False)

    def stem(q):
        return search_chunks(organization_id, q, limit=k, db_path=db_path, expand=True)

    def structure(q):
        return expand_hits(organization_id, q, stem(q), db_path=db_path)

    retrievers: dict[str, Retriever] = {"exact": exact, "stem": stem, "structure": structure}
    if embeddings.is_enabled():
        def hybrid(q):
            lexical = search_chunks(organization_id, q, limit=k * 3, db_path=db_path, expand=True)
            merged, _ = hybrid_merge(organization_id, q, lexical, k, db_path, embedder=embedder)
            return expand_hits(organization_id, q, merged, db_path=db_path)
        retrievers["hybrid"] = hybrid
    return retrievers


def make_known_item_questions(
    organization_id: str,
    *,
    count: int = 40,
    words_per_question: int = 4,
    seed: int = 7,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Starter questions generated from the documents themselves (no AI model).

    For a sample of chunks it picks the rarest words of the chunk (rare = few other chunks
    contain them) and asks for them. The expected answer is that chunk's document and page.
    This checks that retrieval is not broken and lets you compare strategies, but real
    questions written by people are always better: use these only as a baseline.
    """
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT c.id, c.page_number, c.section_label, c.content, d.title "
            "FROM chunks c JOIN documents d ON d.id = c.document_id "
            "WHERE c.organization_id = ? AND length(c.content) >= 60 ORDER BY c.id",
            (organization_id,),
        ).fetchall()
    if not rows:
        return []

    def words(text: str) -> list[str]:
        return [w for w in query_terms(text)[1] if not w.isdigit() and len(w) >= 4]

    chunk_words = {r["id"]: set(words(r["content"])) for r in rows}
    frequency: Counter[str] = Counter()
    for ws in chunk_words.values():
        frequency.update(ws)
    total = len(rows)

    sample = random.Random(seed).sample(rows, min(count, total))
    questions = []
    for row in sorted(sample, key=lambda r: r["id"]):
        candidates = sorted(chunk_words[row["id"]], key=lambda w: (frequency[w], w))
        picked = [w for w in candidates if frequency[w] <= max(1, total // 5)][:words_per_question]
        if len(picked) < 2:
            continue
        expect: dict[str, Any] = {"title_contains": row["title"], "text_contains": picked[0]}
        if row["page_number"] is not None:
            expect["page"] = row["page_number"]
        questions.append({
            "question": " ".join(picked),
            "expect": expect,
            "note": f"synthetic; idf≈{math.log(total / frequency[picked[0]]):.1f}",
        })
    return questions
