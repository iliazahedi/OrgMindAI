"""Optional semantic search with local Ollama embeddings.

Disabled unless ORGMIND_EMBED_MODEL is set (for example ``bge-m3``). Vectors are
stored in SQLite (table ``chunk_embeddings``) and compared by cosine similarity,
which is fast enough for tens of thousands of chunks on a laptop.
"""
from __future__ import annotations

import json
import math
import os
from array import array
from pathlib import Path
from typing import Callable, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .database import database_connection, initialize_database
from .llm import get_base_url, get_timeout
from .normalization import normalize_persian

Embedder = Callable[[Sequence[str]], list[list[float]]]
MAX_EMBED_CHARS = 2000


def get_embed_model() -> str:
    return os.getenv("ORGMIND_EMBED_MODEL", "").strip()


def is_enabled() -> bool:
    return bool(get_embed_model())


def ollama_embed(texts: Sequence[str]) -> list[list[float]]:
    """Embed texts with Ollama's /api/embed endpoint."""
    payload = json.dumps(
        {"model": get_embed_model(), "input": list(texts)}, ensure_ascii=False
    ).encode("utf-8")
    request = Request(
        get_base_url() + "/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=get_timeout()) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise RuntimeError(f"خطای Ollama هنگام embedding: HTTP {error.code}") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError("اتصال به Ollama برای embedding برقرار نشد.") from error
    vectors = data.get("embeddings")
    if not vectors or len(vectors) != len(texts):
        raise RuntimeError("پاسخ embedding نامعتبر است؛ نام مدل embedding را بررسی کن.")
    return vectors


def _unit(vector: Sequence[float]) -> array:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return array("f", (x / norm for x in vector))


def _prepare(text: str, label: str | None) -> str:
    return normalize_persian(f"{label}\n{text}" if label else text)[:MAX_EMBED_CHARS]


def embed_pending(
    organization_id: str | None = None,
    db_path: str | Path | None = None,
    *,
    embedder: Embedder | None = None,
    batch_size: int = 16,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Embed every chunk that has no vector for the current model; return how many."""
    embedder = embedder or ollama_embed
    model = get_embed_model() or "custom"
    initialize_database(db_path)
    sql = (
        "SELECT c.id, c.organization_id, c.section_label, c.content FROM chunks c "
        "LEFT JOIN chunk_embeddings e ON e.chunk_id = c.id AND e.model = ? "
        "WHERE e.chunk_id IS NULL"
    )
    params: list = [model]
    if organization_id:
        sql += " AND c.organization_id = ?"
        params.append(organization_id)
    with database_connection(db_path) as connection:
        rows = connection.execute(sql, params).fetchall()
    done = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        vectors = embedder([_prepare(r["content"], r["section_label"]) for r in batch])
        with database_connection(db_path) as connection:
            for row, vector in zip(batch, vectors, strict=True):
                unit = _unit(vector)
                connection.execute(
                    "INSERT OR REPLACE INTO chunk_embeddings"
                    "(chunk_id, organization_id, model, dim, vector) VALUES (?, ?, ?, ?, ?)",
                    (row["id"], row["organization_id"], model, len(unit), unit.tobytes()),
                )
        done += len(batch)
        if progress:
            progress(done, len(rows))
    return done


def semantic_search(
    organization_id: str,
    question: str,
    limit: int = 5,
    db_path: str | Path | None = None,
    *,
    include_inactive: bool = False,
    embedder: Embedder | None = None,
) -> list[dict]:
    """Chunks of one organization ordered by cosine similarity to the question."""
    embedder = embedder or ollama_embed
    model = get_embed_model() or "custom"
    query = _unit(embedder([normalize_persian(question)])[0])
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            """SELECT c.id AS chunk_id, c.document_id, c.organization_id, c.chunk_index,
                      c.page_number, c.section_label, c.content, c.extraction_method,
                      d.title, d.original_filename, d.legal_status, e.vector, e.dim
               FROM chunk_embeddings e
               JOIN chunks c ON c.id = e.chunk_id
               JOIN documents d ON d.id = c.document_id
               WHERE e.organization_id = ? AND e.model = ?
                 AND (? OR d.legal_status NOT IN ('superseded', 'repealed'))""",
            (organization_id, model, 1 if include_inactive else 0),
        ).fetchall()
    scored = []
    for row in rows:
        if row["dim"] != len(query):
            continue  # vectors from another model size; ignore until re-embedded
        vector = array("f")
        vector.frombytes(row["vector"])
        score = sum(a * b for a, b in zip(query, vector, strict=True))
        item = {k: row[k] for k in row.keys() if k not in ("vector", "dim")}
        item["semantic_score"] = score
        scored.append(item)
    scored.sort(key=lambda item: -item["semantic_score"])
    return scored[: max(1, min(int(limit), 50))]
