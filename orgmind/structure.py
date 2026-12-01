"""Structure-aware retrieval for legal / regulatory documents.

Plain keyword search returns the chunks that *contain the words*. A legal question
often needs more than that:

* «ماده 21 چه می‌گوید؟» should return the whole article, not whichever chunk BM25 ranks first;
* a long article is split into several chunks, and the answer may sit in the next one;
* the text says «طبق ماده 10 این قانون ...» - the answer depends on article 10, which
  shares no word with the question.

``expand_hits`` adds those chunks around the normal search results and marks each one
with an ``origin`` (``search`` | ``article`` | ``continuation`` | ``reference``).
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from .config import DB_PATH
from .database import find_article_chunks, get_adjacent_chunk, query_terms
from .normalization import normalize_persian

_ARTICLE_REF = re.compile(r"ماده\s*(\d+)(?:\s*(مکرر))?")
MAX_EXPANDED_HITS = 3        # how many top hits get a continuation / references
MAX_ARTICLES_IN_QUESTION = 2


def expansion_enabled() -> bool:
    return os.getenv("ORGMIND_STRUCTURE_EXPANSION", "1").strip().lower() not in {"0", "false", "no", "off"}


def article_keys(text: str) -> list[str]:
    """Article references in a text as normalized keys: «21» or «5 مکرر»."""
    keys = []
    for number, repeated in _ARTICLE_REF.findall(normalize_persian(text or "")):
        key = f"{number} مکرر" if repeated else number
        if key not in keys:
            keys.append(key)
    return keys


def _label_base(label: str | None) -> str:
    return normalize_persian(label or "")


def database_exists(db_path: str | Path | None = None) -> bool:
    return Path(db_path or DB_PATH).exists()


def expand_hits(
    organization_id: str,
    question: str,
    hits: list[dict[str, Any]],
    *,
    db_path: str | Path | None = None,
    include_inactive: bool = False,
    max_extra: int = 4,
) -> list[dict[str, Any]]:
    """Return ``hits`` plus article lookups, continuations and referenced articles."""
    if not hits and not [a for k, a in query_terms(question)[0] if k == "ماده"]:
        return hits

    seen = {h["chunk_id"] for h in hits if h.get("chunk_id") is not None}
    extras_left = max_extra
    document_ids = list(dict.fromkeys(h["document_id"] for h in hits))

    # 1) the question names an article: put the whole article first
    exact: list[dict[str, Any]] = []
    named = [n for kind, n in query_terms(question)[0] if kind == "ماده"][:MAX_ARTICLES_IN_QUESTION]
    for number in named:
        for item in find_article_chunks(
            organization_id, number, document_ids=document_ids or None,
            include_inactive=include_inactive, limit=3, db_path=db_path,
        ):
            if extras_left <= 0 or item["chunk_id"] in seen:
                continue
            seen.add(item["chunk_id"])
            exact.append({**item, "origin": "article", "coverage": 1.0})
            extras_left -= 1

    # 2) ranked hits, each followed by its continuation when the article was split
    ordered: list[dict[str, Any]] = []
    for position, hit in enumerate(hits):
        ordered.append({**hit, "origin": hit.get("origin", "search")})
        if position >= MAX_EXPANDED_HITS or extras_left <= 0 or hit.get("chunk_index") is None:
            continue
        following = get_adjacent_chunk(
            organization_id, hit["document_id"], hit["chunk_index"], 1, db_path
        )
        if (
            following
            and following["chunk_id"] not in seen
            and hit.get("section_label")
            and _label_base(following["section_label"]) == _label_base(hit["section_label"])
        ):
            seen.add(following["chunk_id"])
            ordered.append({**following, "origin": "continuation", "coverage": None,
                            "referenced_by": hit.get("chunk_id")})
            extras_left -= 1

    # 3) articles cited inside the best hits («طبق ماده 10 ...»)
    references: list[dict[str, Any]] = []
    for hit in hits[:2]:
        own = set(article_keys(hit.get("section_label") or ""))
        for key in article_keys(hit["content"]):
            if key in own or extras_left <= 0:
                continue
            for item in find_article_chunks(
                organization_id, key, document_ids=[hit["document_id"]],
                include_inactive=include_inactive, limit=1, db_path=db_path,
            ):
                if item["chunk_id"] in seen:
                    continue
                seen.add(item["chunk_id"])
                references.append({**item, "origin": "reference", "coverage": None,
                                   "referenced_by": hit.get("chunk_id")})
                extras_left -= 1

    return exact + ordered + references
