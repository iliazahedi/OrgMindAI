"""Very light Persian stemming used only to widen *search*, never for display.

The FTS5 index stores whole words, so «کارمندان» does not match a question that says
«کارمند», and «مرخصی» does not match «مرخصیها» (glued plural). We strip a few
common endings from the *question* and search the stem as a prefix. The rules are
deliberately conservative: short stems are never expanded (they would match
unrelated words such as «کار» -> «کارت»).
"""
from __future__ import annotations

import os

# Longest first, so «ترین» is tried before «ین» and «ی».
_SUFFIXES = ("ترین", "های", "ها", "تری", "تر", "ات", "ان", "ین", "ای", "ام", "اش", "ی")
MIN_STEM_CHARS = 3          # a stem shorter than this is never produced
MIN_PREFIX_STEM_CHARS = 4   # only stems at least this long are used as prefix queries


def expansion_enabled() -> bool:
    return os.getenv("ORGMIND_QUERY_EXPANSION", "1").strip().lower() not in {"0", "false", "no", "off"}


def stem(token: str) -> str:
    """Strip one common Persian ending (token must already be normalized)."""
    if token.isdigit() or len(token) < MIN_STEM_CHARS + 1:
        return token
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= MIN_STEM_CHARS:
            return token[: -len(suffix)]
    return token


def prefix_stem(token: str) -> str | None:
    """Word start to search as a prefix, or None if that would be too broad.

    The question may use the base form («کارمند») while the document says «کارمندان»,
    or the other way round; searching the stem as a prefix finds both. Numbers and
    short stems (< 4 letters) are never expanded.
    """
    if token.isdigit():
        return None
    stemmed = stem(token)
    return stemmed if len(stemmed) >= MIN_PREFIX_STEM_CHARS else None
