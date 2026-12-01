from __future__ import annotations

import re
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager
from typing import Any, Iterator

from .config import DB_PATH, INDEX_VERSION
from .normalization import normalize_persian
from .stopwords import PERSIAN_STOPWORDS


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")
    return connection


@contextmanager
def database_connection(
    db_path: str | Path | None = None
) -> Iterator[sqlite3.Connection]:
    """اتصال را باز می‌کند و در پایان تراکنش را ثبت (یا در خطا برگردانده) و می‌بندد."""

    connection = get_connection(db_path)

    try:
        yield connection
        connection.commit()

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


def initialize_database(db_path: str | Path | None = None) -> None:
    with database_connection(db_path) as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS organizations (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                organization_id TEXT NOT NULL,
                title TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                stored_path TEXT NOT NULL,
                file_extension TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'indexed',
                version INTEGER NOT NULL DEFAULT 1,
                uploaded_at TEXT NOT NULL,
                FOREIGN KEY (organization_id) REFERENCES organizations(id) ON DELETE CASCADE,
                UNIQUE (organization_id, sha256)
            );

            CREATE INDEX IF NOT EXISTS idx_documents_org
                ON documents(organization_id, uploaded_at DESC);

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL,
                organization_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                page_number INTEGER,
                section_label TEXT,
                content TEXT NOT NULL,
                extraction_method TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
                FOREIGN KEY (organization_id) REFERENCES organizations(id) ON DELETE CASCADE,
                UNIQUE(document_id, chunk_index)
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_org_doc
                ON chunks(organization_id, document_id);

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                organization_id UNINDEXED,
                content,
                tokenize = 'unicode61'
            );

            CREATE TABLE IF NOT EXISTS meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunk_embeddings (
                chunk_id INTEGER PRIMARY KEY,
                organization_id TEXT NOT NULL,
                model TEXT NOT NULL,
                dim INTEGER NOT NULL,
                vector BLOB NOT NULL,
                FOREIGN KEY (chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_embeddings_org
                ON chunk_embeddings(organization_id, model);

            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                is_admin INTEGER NOT NULL DEFAULT 0,
                is_active INTEGER NOT NULL DEFAULT 1,
                failed_attempts INTEGER NOT NULL DEFAULT 0,
                locked_until TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS memberships (
                user_id TEXT NOT NULL,
                organization_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('viewer', 'editor', 'admin')),
                PRIMARY KEY (user_id, organization_id),
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE,
                FOREIGN KEY (organization_id) REFERENCES organizations(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                username TEXT,
                organization_id TEXT,
                action TEXT NOT NULL,
                detail TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_log(ts DESC);

            CREATE TABLE IF NOT EXISTS api_tokens (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                name TEXT NOT NULL,
                token_hash TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL,
                last_used_at TEXT,
                revoked INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS qa_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                organization_id TEXT NOT NULL,
                username TEXT,
                question TEXT NOT NULL,
                status TEXT NOT NULL,
                confidence TEXT,
                cached INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER,
                source_count INTEGER NOT NULL DEFAULT 0,
                document_ids TEXT,
                warning_count INTEGER NOT NULL DEFAULT 0,
                channel TEXT NOT NULL DEFAULT 'web'
            );

            CREATE INDEX IF NOT EXISTS idx_qa_org_ts ON qa_log(organization_id, ts DESC);

            CREATE TABLE IF NOT EXISTS answer_cache (
                key TEXT PRIMARY KEY,
                organization_id TEXT NOT NULL,
                question TEXT NOT NULL,
                payload TEXT NOT NULL,
                created_at TEXT NOT NULL,
                hits INTEGER NOT NULL DEFAULT 0
            );

            CREATE INDEX IF NOT EXISTS idx_cache_org ON answer_cache(organization_id, created_at DESC);

            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                organization_id TEXT NOT NULL,
                username TEXT,
                question TEXT NOT NULL,
                answer TEXT,
                rating INTEGER NOT NULL,
                comment TEXT,
                source_ids TEXT
            );

            -- 0.6: per-user usage limits, Telegram accounts and one-time link codes
            CREATE TABLE IF NOT EXISTS user_limits (
                user_id TEXT PRIMARY KEY,
                daily_limit INTEGER NOT NULL DEFAULT 0,
                monthly_limit INTEGER NOT NULL DEFAULT 0,
                expires_at TEXT,
                web_allowed INTEGER NOT NULL DEFAULT 1,
                telegram_allowed INTEGER NOT NULL DEFAULT 1,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS telegram_links (
                chat_id INTEGER PRIMARY KEY,
                user_id TEXT NOT NULL UNIQUE,
                telegram_username TEXT,
                active_org_id TEXT,
                linked_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS link_codes (
                code_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                used INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_qa_user_ts ON qa_log(username, ts DESC);
            """
        )

        _ensure_document_columns(connection)
        _ensure_index_version(connection)


# Legal / lifecycle metadata added in 0.3 (older databases are migrated in place).
LEGAL_STATUSES = ("active", "draft", "superseded", "repealed")
_INACTIVE_STATUSES = ("superseded", "repealed")
_DOCUMENT_EXTRA_COLUMNS = {
    "legal_status": "TEXT NOT NULL DEFAULT 'active'",
    "approved_at": "TEXT",
    "doc_number": "TEXT",
    "notes": "TEXT",
    "replaces_id": "TEXT",
}


def _ensure_document_columns(connection: sqlite3.Connection) -> None:
    existing = {row["name"] for row in connection.execute("PRAGMA table_info(documents)")}
    for name, ddl in _DOCUMENT_EXTRA_COLUMNS.items():
        if name not in existing:
            connection.execute(f"ALTER TABLE documents ADD COLUMN {name} {ddl}")


def _fts_text(content: str, section_label: str | None) -> str:
    """Text that goes into the search index for one chunk.

    The section label (e.g. «ماده 5», a Word heading, a sheet name) is indexed
    together with the content so it can be matched by the question.
    """
    if section_label:
        return normalize_persian(f"{section_label}\n{content}")
    return normalize_persian(content)


def _rebuild_fts(connection: sqlite3.Connection) -> int:
    connection.execute("DELETE FROM chunks_fts")
    rows = connection.execute(
        "SELECT id, organization_id, section_label, content FROM chunks"
    ).fetchall()
    connection.executemany(
        "INSERT INTO chunks_fts(rowid, chunk_id, organization_id, content) VALUES (?, ?, ?, ?)",
        [
            (r["id"], str(r["id"]), r["organization_id"], _fts_text(r["content"], r["section_label"]))
            for r in rows
        ],
    )
    return len(rows)


def _ensure_index_version(connection: sqlite3.Connection) -> None:
    """Re-index automatically when the normalization rules have changed."""
    row = connection.execute(
        "SELECT value FROM meta WHERE key = 'index_version'"
    ).fetchone()
    if row is None or row["value"] != INDEX_VERSION:
        _rebuild_fts(connection)
        connection.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('index_version', ?)",
            (INDEX_VERSION,),
        )


def reindex_fts(db_path: str | Path | None = None) -> int:
    """Rebuild the whole search index from the stored chunks."""
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        return _rebuild_fts(connection)


def create_organization(name: str, db_path: str | Path | None = None) -> str:
    clean_name = " ".join((name or "").split())
    if len(clean_name) < 2:
        raise ValueError("نام سازمان باید حداقل دو نویسه باشد.")
    organization_id = str(uuid.uuid4())
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        connection.execute(
            "INSERT INTO organizations(id, name, created_at) VALUES (?, ?, ?)",
            (organization_id, clean_name, _now()),
        )
    return organization_id


def list_organizations(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            "SELECT id, name, created_at FROM organizations ORDER BY name COLLATE NOCASE"
        ).fetchall()
    return [dict(row) for row in rows]


def get_organization(organization_id: str, db_path: str | Path | None = None) -> dict[str, Any] | None:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT id, name, created_at FROM organizations WHERE id = ?",
            (organization_id,),
        ).fetchone()
    return dict(row) if row else None


def find_document_by_hash(
    organization_id: str, sha256: str, db_path: str | Path | None = None
) -> dict[str, Any] | None:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM documents WHERE organization_id = ? AND sha256 = ?",
            (organization_id, sha256),
        ).fetchone()
    return dict(row) if row else None


def _clean_legal_status(value: str | None) -> str:
    value = (value or "active").strip().lower()
    if value not in LEGAL_STATUSES:
        raise ValueError(f"وضعیت قانونی نامعتبر است: {value}")
    return value


def insert_document(
    document: dict[str, Any],
    chunks: list[dict[str, Any]],
    db_path: str | Path | None = None,
) -> None:
    """Insert document metadata, chunks, and FTS rows in one transaction."""
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        connection.execute(
            """INSERT INTO documents(
                id, organization_id, title, original_filename, stored_path,
                file_extension, sha256, status, version, uploaded_at,
                legal_status, approved_at, doc_number, notes, replaces_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                document["id"], document["organization_id"], document["title"],
                document["original_filename"], document["stored_path"],
                document["file_extension"], document["sha256"],
                document.get("status", "indexed"), document.get("version", 1),
                document.get("uploaded_at", _now()),
                _clean_legal_status(document.get("legal_status")),
                document.get("approved_at"), document.get("doc_number"),
                document.get("notes"), document.get("replaces_id"),
            ),
        )
        for chunk in chunks:
            cursor = connection.execute(
                """INSERT INTO chunks(
                    document_id, organization_id, chunk_index, page_number,
                    section_label, content, extraction_method
                ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    document["id"], document["organization_id"], chunk["chunk_index"],
                    chunk.get("page_number"), chunk.get("section_label"),
                    chunk["content"], chunk.get("extraction_method", "text"),
                ),
            )
            chunk_id = cursor.lastrowid
            indexed_text = _fts_text(chunk["content"], chunk.get("section_label"))
            connection.execute(
                "INSERT INTO chunks_fts(rowid, chunk_id, organization_id, content) "
                "VALUES (?, ?, ?, ?)",
                (chunk_id, str(chunk_id), document["organization_id"], indexed_text),
            )


def list_documents(organization_id: str, db_path: str | Path | None = None) -> list[dict[str, Any]]:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            """SELECT d.id, d.title, d.original_filename, d.file_extension,
                      d.status, d.version, d.uploaded_at, d.stored_path,
                      d.legal_status, d.approved_at, d.doc_number, d.notes, d.replaces_id,
                      COUNT(c.id) AS chunk_count
               FROM documents d
               LEFT JOIN chunks c ON c.document_id = d.id
               WHERE d.organization_id = ?
               GROUP BY d.id
               ORDER BY d.uploaded_at DESC""",
            (organization_id,),
        ).fetchall()
    return [dict(row) for row in rows]


_ARTICLE_IN_QUERY = re.compile(r"(ماده|تبصره|فصل)\s*(\d+)")


def query_terms(question: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Split a question into (article phrases, plain search tokens).

    * عملگرها و علائم نگارشی ورودی کاربر مستقیماً اجرا نمی‌شوند.
    * عددها (حتی تک‌رقمی) حفظ می‌شوند؛ ارقام فارسی و لاتین یکسان‌اند.
    * حرف‌های ربط و اضافه‌ی پرتکرار حذف می‌شوند.
    * عبارت‌هایی مانند «ماده 5» به‌صورت یک عبارت کامل در نظر گرفته می‌شوند.
    """
    normalized = normalize_persian(question).lower()

    tokens = [
        token
        for token in re.findall(r"\w+", normalized.replace("_", " "))
        if token.isdigit() or len(token) > 1
    ]

    phrases = list(dict.fromkeys(_ARTICLE_IN_QUERY.findall(normalized)))
    consumed = {part for pair in phrases for part in pair}

    meaningful = [
        t for t in tokens
        if t not in PERSIAN_STOPWORDS and t not in consumed
    ]
    # If everything was filtered out, fall back to the raw tokens.
    if not meaningful and not phrases:
        meaningful = tokens

    return phrases, list(dict.fromkeys(meaningful))[:12]


def _fts_query(question: str) -> str:
    """تبدیل سؤال به عبارت قابل استفاده در SQLite FTS5 (بدون اجرای عملگرهای کاربر)."""
    phrases, unique_tokens = query_terms(question)
    parts = [f'"{kind} {number}"' for kind, number in phrases]
    parts += [
        '"' + token.replace('"', '""') + '"'
        for token in unique_tokens
    ]
    return " OR ".join(parts)


def _fts_query_expanded(question: str) -> str:
    """Like _fts_query, plus prefix searches on light Persian stems («کارمندان» ~ «کارمند»)."""
    from .stemming import prefix_stem

    phrases, tokens = query_terms(question)
    parts = [f'"{kind} {number}"' for kind, number in phrases]
    for token in tokens:
        stem_ = prefix_stem(token)
        # The prefix term already matches the exact word, so it replaces it; keeping both
        # would count the same word twice and over-weight common words in BM25.
        if stem_:
            parts.append('"' + stem_.replace('"', '""') + '" *')
        else:
            parts.append('"' + token.replace('"', '""') + '"')
    return " OR ".join(dict.fromkeys(parts))


def _coverage(
    phrases: list[tuple[str, str]],
    tokens: list[str],
    content: str,
    section_label: str | None,
) -> float:
    """Fraction of the question's search terms that really occur in a chunk."""
    total = len(phrases) + len(tokens)
    if not total:
        return 0.0
    haystack = normalize_persian(f"{section_label or ''}\n{content}").lower()
    from .stemming import stem

    words = set(re.findall(r"\w+", haystack.replace("_", " ")))
    stems = {stem(w) for w in words}
    flat = re.sub(r"\s+", " ", haystack)
    hits = sum(1 for t in tokens if t in words or stem(t) in stems)
    hits += sum(1 for kind, number in phrases if f"{kind} {number}" in flat)
    return hits / total


def _prefer_named_articles(
    results: list[dict[str, Any]], named: list[str], tokens: list[str]
) -> list[dict[str, Any]]:
    """For «ماده ۵ آیین‌نامه استخدامی چه می‌گوید؟»: chunks that ARE article 5 come first, and
    among several documents the one whose title shares the most words with the question wins.
    BM25 alone ranks the title page first, because it contains every word of the document's name."""
    from .stemming import stem

    patterns = [_article_pattern(number) for number in named]

    def key(item: dict[str, Any]) -> tuple[int, int]:
        label = normalize_persian(item.get("section_label") or "")
        if not any(p.search(label) for p in patterns):
            return (1, 0)
        title_words = {stem(w) for w in re.findall(r"\w+", normalize_persian(item["title"]).lower())}
        return (0, -sum(1 for t in tokens if stem(t) in title_words))

    return sorted(results, key=key)          # stable: BM25 order is kept inside each group


def search_chunks(
    organization_id: str,
    question: str,
    limit: int = 5,
    db_path: str | Path | None = None,
    *,
    include_inactive: bool = False,
    expand: bool | None = None,
) -> list[dict[str, Any]]:
    """Lexical retrieval scoped to one organization; no cross-org search.

    Documents marked ``superseded`` or ``repealed`` are skipped unless
    ``include_inactive`` is true, so an answer never quotes an annulled rule
    by accident. Every hit carries ``coverage`` (0..1): the share of the
    question's terms found in that chunk.
    """
    from .stemming import expansion_enabled

    use_expansion = expansion_enabled() if expand is None else expand
    query = (_fts_query_expanded if use_expansion else _fts_query)(question)
    if not query:
        return []
    phrases, tokens = query_terms(question)
    named = [number for kind, number in phrases if kind == "ماده"]
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        rows = connection.execute(
            """SELECT c.id AS chunk_id, c.document_id, c.organization_id,
                      c.chunk_index, c.page_number, c.section_label, c.content,
                      c.extraction_method, d.title, d.original_filename,
                      d.legal_status, bm25(chunks_fts) AS rank
               FROM chunks_fts
               JOIN chunks c ON c.id = chunks_fts.rowid
               JOIN documents d ON d.id = c.document_id
               WHERE chunks_fts MATCH ?
                 AND chunks_fts.organization_id = ?
                 AND c.organization_id = ?
                 AND (? OR d.legal_status NOT IN ('superseded', 'repealed'))
               ORDER BY bm25(chunks_fts) ASC
               LIMIT ?""",
            (
                query, organization_id, organization_id,
                1 if include_inactive else 0,
                50 if named else max(1, min(int(limit), 50)),
            ),
        ).fetchall()
    results = []
    for row in rows:
        item = dict(row)
        item["coverage"] = _coverage(phrases, tokens, item["content"], item["section_label"])
        results.append(item)
    if named:
        results = _prefer_named_articles(results, named, tokens)
    return results[: max(1, min(int(limit), 50))]


def _article_pattern(article: str) -> re.Pattern[str]:
    """«21» matches «ماده 21» and «ماده 21، تبصره 1» but not «ماده 210» or «ماده 21 مکرر»."""
    pattern = rf"(?<!\d)ماده {re.escape(article)}(?!\d)"
    if "مکرر" not in article:
        pattern += r"(?! مکرر)"
    return re.compile(pattern)


def find_article_chunks(
    organization_id: str,
    article: str,
    *,
    document_ids: list[str] | None = None,
    include_inactive: bool = False,
    limit: int = 8,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Chunks whose section label names the given article («21» or «5 مکرر»)."""
    initialize_database(db_path)
    sql = """SELECT c.id AS chunk_id, c.document_id, c.organization_id, c.chunk_index,
                    c.page_number, c.section_label, c.content, c.extraction_method,
                    d.title, d.original_filename, d.legal_status
             FROM chunks c JOIN documents d ON d.id = c.document_id
             WHERE c.organization_id = ? AND c.section_label LIKE ?
               AND (? OR d.legal_status NOT IN ('superseded', 'repealed'))"""
    params: list[Any] = [organization_id, f"%ماده {article}%", 1 if include_inactive else 0]
    if document_ids:
        sql += " AND c.document_id IN (" + ",".join("?" * len(document_ids)) + ")"
        params += list(document_ids)
    sql += " ORDER BY d.uploaded_at DESC, c.document_id, c.chunk_index LIMIT 300"
    with database_connection(db_path) as connection:
        rows = connection.execute(sql, params).fetchall()
    pattern = _article_pattern(article)
    found = [dict(r) for r in rows if pattern.search(normalize_persian(r["section_label"] or ""))]
    return found[:limit]


def get_adjacent_chunk(
    organization_id: str,
    document_id: str,
    chunk_index: int,
    offset: int = 1,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """The chunk ``offset`` positions after (or before) the given one in the same document."""
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute(
            """SELECT c.id AS chunk_id, c.document_id, c.organization_id, c.chunk_index,
                      c.page_number, c.section_label, c.content, c.extraction_method,
                      d.title, d.original_filename, d.legal_status
               FROM chunks c JOIN documents d ON d.id = c.document_id
               WHERE c.document_id = ? AND c.organization_id = ? AND c.chunk_index = ?""",
            (document_id, organization_id, chunk_index + offset),
        ).fetchone()
    return dict(row) if row else None


def find_similar_documents(
    organization_id: str,
    title: str,
    *,
    threshold: float = 0.72,
    limit: int = 3,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Existing documents whose title looks like ``title`` (probably an older version)."""
    import difflib

    def squash(text: str) -> str:
        return " ".join(re.findall(r"\w+", normalize_persian(text).lower().replace("_", " ")))

    wanted = squash(title)
    if not wanted:
        return []
    scored = []
    for doc in list_documents(organization_id, db_path):
        ratio = difflib.SequenceMatcher(None, wanted, squash(doc["title"])).ratio()
        if ratio >= threshold:
            scored.append({"id": doc["id"], "title": doc["title"], "version": doc["version"],
                           "legal_status": doc["legal_status"], "similarity": round(ratio, 3)})
    scored.sort(key=lambda item: (-item["similarity"], -item["version"]))
    return scored[:limit]


def get_version_chain(
    organization_id: str, document_id: str, db_path: str | Path | None = None
) -> list[dict[str, Any]]:
    """Every version of a document, oldest first (follows ``replaces_id`` both ways)."""
    documents = {d["id"]: d for d in list_documents(organization_id, db_path)}
    if document_id not in documents:
        return []
    root = document_id
    seen = {root}
    while documents[root].get("replaces_id") in documents and documents[root]["replaces_id"] not in seen:
        root = documents[root]["replaces_id"]
        seen.add(root)
    successors = {d["replaces_id"]: d for d in documents.values() if d.get("replaces_id")}
    chain, current, guard = [documents[root]], root, 0
    while current in successors and guard < 1000:
        current = successors[current]["id"]
        chain.append(documents[current])
        guard += 1
    return chain


def get_document(
    organization_id: str, document_id: str, db_path: str | Path | None = None
) -> dict[str, Any] | None:
    initialize_database(db_path)
    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM documents WHERE id = ? AND organization_id = ?",
            (document_id, organization_id),
        ).fetchone()
    return dict(row) if row else None


def update_document_metadata(
    organization_id: str,
    document_id: str,
    *,
    title: str | None = None,
    legal_status: str | None = None,
    approved_at: str | None = None,
    doc_number: str | None = None,
    notes: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Edit lifecycle metadata of one document (None = leave unchanged)."""
    fields: dict[str, Any] = {}
    if title is not None:
        clean_title = " ".join(title.split())
        if not clean_title:
            raise ValueError("عنوان سند نمی‌تواند خالی باشد.")
        fields["title"] = clean_title
    if legal_status is not None:
        fields["legal_status"] = _clean_legal_status(legal_status)
    for name, value in (("approved_at", approved_at), ("doc_number", doc_number), ("notes", notes)):
        if value is not None:
            fields[name] = value.strip() or None
    if not fields:
        return get_document(organization_id, document_id, db_path)
    initialize_database(db_path)
    assignments = ", ".join(f"{name} = ?" for name in fields)
    with database_connection(db_path) as connection:
        cursor = connection.execute(
            f"UPDATE documents SET {assignments} WHERE id = ? AND organization_id = ?",
            (*fields.values(), document_id, organization_id),
        )
        if cursor.rowcount == 0:
            return None
    return get_document(organization_id, document_id, db_path)


def get_document_chunks(
    organization_id: str,
    document_id: str,
    page_number: int | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """All chunks of one document (optionally one page), in reading order."""
    initialize_database(db_path)
    sql = (
        "SELECT id AS chunk_id, chunk_index, page_number, section_label, content "
        "FROM chunks WHERE document_id = ? AND organization_id = ?"
    )
    params: list[Any] = [document_id, organization_id]
    if page_number is not None:
        sql += " AND page_number = ?"
        params.append(page_number)
    sql += " ORDER BY chunk_index"
    with database_connection(db_path) as connection:
        rows = connection.execute(sql, params).fetchall()
    return [dict(row) for row in rows]


def delete_document(
    organization_id: str,
    document_id: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """حذف یک سند، قطعه‌ها، بردارها و ردیف‌های شاخص جست‌وجوی آن.

    فقط اگر سند متعلق به همان سازمان باشد حذف می‌شود. اطلاعات سند حذف‌شده
    (از جمله stored_path) برگردانده می‌شود تا فراخواننده فایل اصلی را پاک کند.
    """
    initialize_database(db_path)

    with database_connection(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM documents WHERE id = ? AND organization_id = ?",
            (document_id, organization_id),
        ).fetchone()

        if row is None:
            return None

        connection.execute(
            "DELETE FROM chunks_fts WHERE rowid IN "
            "(SELECT id FROM chunks WHERE document_id = ?)",
            (document_id,),
        )
        # chunks and chunk_embeddings go away through ON DELETE CASCADE.
        connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))

    return dict(row)
