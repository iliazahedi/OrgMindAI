"""Compare two versions of a document article by article.

Legal texts change in small steps: one article is reworded, another is added. This
module groups each document's chunks by article («ماده 21» with all its تبصره‌ها),
then reports which articles were added, removed or modified, with a word-level diff.
"""
from __future__ import annotations

import difflib
import html
import re
from pathlib import Path
from typing import Any

from .database import database_connection, initialize_database
from .normalization import normalize_persian
from .structure import article_keys

_LEADING_LABEL = re.compile(r"^\[[^\]\n]{1,80}\]\n")
_WORD = re.compile(r"\S+")
PREAMBLE = "بدون شماره ماده"


def _clean_chunk_text(text: str) -> str:
    return _LEADING_LABEL.sub("", text or "").strip()


def _group_key(section_label: str | None) -> str:
    """«فصل 2 › ماده 21، تبصره 1» -> «ماده 21»; no article -> the label itself."""
    keys = article_keys(section_label or "")
    if keys:
        return f"ماده {keys[0]}"
    return (section_label or "").strip() or PREAMBLE


def document_articles(
    organization_id: str, document_id: str, db_path: str | Path | None = None
) -> dict[str, str]:
    """Ordered ``{article label: full text}`` of one document."""
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT section_label, content FROM chunks "
            "WHERE document_id = ? AND organization_id = ? ORDER BY chunk_index",
            (document_id, organization_id),
        ).fetchall()
    grouped: dict[str, list[str]] = {}
    for row in rows:
        grouped.setdefault(_group_key(row["section_label"]), []).append(_clean_chunk_text(row["content"]))
    return {key: "\n".join(parts).strip() for key, parts in grouped.items()}


def _words(text: str) -> list[str]:
    return _WORD.findall(normalize_persian(text))


def word_diff(old: str, new: str) -> list[tuple[str, str]]:
    """[(op, text)] with op in equal / delete / insert, word by word."""
    old_words, new_words = _words(old), _words(new)
    matcher = difflib.SequenceMatcher(None, old_words, new_words, autojunk=False)
    ops: list[tuple[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            ops.append(("equal", " ".join(old_words[i1:i2])))
        else:
            if i2 > i1:
                ops.append(("delete", " ".join(old_words[i1:i2])))
            if j2 > j1:
                ops.append(("insert", " ".join(new_words[j1:j2])))
    return ops


def diff_to_html(ops: list[tuple[str, str]]) -> str:
    """Escaped HTML: removed words in <del>, new words in <ins>."""
    parts = []
    for op, text in ops:
        escaped = html.escape(text)
        parts.append({"equal": escaped, "delete": f"<del>{escaped}</del>",
                      "insert": f"<ins>{escaped}</ins>"}[op])
    return " ".join(parts)


def _sort_key(label: str) -> tuple[int, int, str]:
    match = re.match(r"ماده (\d+)(?: (مکرر))?", label)
    if match:
        return (1, int(match.group(1)) * 2 + (1 if match.group(2) else 0), label)
    return (0, 0, label)


def compare_texts(old: dict[str, str], new: dict[str, str]) -> dict[str, Any]:
    added, removed, modified, unchanged = [], [], [], 0
    for label in sorted(set(old) | set(new), key=_sort_key):
        if label not in old:
            added.append({"label": label, "text": new[label]})
        elif label not in new:
            removed.append({"label": label, "text": old[label]})
        else:
            a, b = " ".join(_words(old[label])), " ".join(_words(new[label]))
            if a == b:
                unchanged += 1
                continue
            ratio = difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()
            modified.append({
                "label": label, "similarity": round(ratio, 3),
                "old": old[label], "new": new[label], "ops": word_diff(old[label], new[label]),
            })
    return {
        "added": added, "removed": removed, "modified": modified, "unchanged": unchanged,
        "summary": {"added": len(added), "removed": len(removed),
                    "modified": len(modified), "unchanged": unchanged},
    }


def compare_documents(
    organization_id: str, old_document_id: str, new_document_id: str,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    return compare_texts(
        document_articles(organization_id, old_document_id, db_path),
        document_articles(organization_id, new_document_id, db_path),
    )


def comparison_to_markdown(result: dict[str, Any], old_title: str = "نسخهٔ قدیم", new_title: str = "نسخهٔ جدید") -> str:
    s = result["summary"]
    lines = [
        f"# مقایسهٔ «{old_title}» و «{new_title}»", "",
        f"- اضافه‌شده: {s['added']}", f"- حذف‌شده: {s['removed']}",
        f"- تغییرکرده: {s['modified']}", f"- بدون تغییر: {s['unchanged']}", "",
    ]
    for item in result["modified"]:
        rendered = " ".join(
            {"equal": t, "delete": f"~~{t}~~", "insert": f"**{t}**"}[op] for op, t in item["ops"]
        )
        lines += [f"## {item['label']} (شباهت {item['similarity']:.0%})", "", rendered, ""]
    for title, key in (("مواد اضافه‌شده", "added"), ("مواد حذف‌شده", "removed")):
        if result[key]:
            lines += [f"## {title}", ""]
            for item in result[key]:
                lines += [f"### {item['label']}", "", item["text"], ""]
    return "\n".join(lines).strip() + "\n"
