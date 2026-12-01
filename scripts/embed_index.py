"""Build (or refresh) semantic vectors for every stored chunk.

    python scripts/embed_index.py                 # all organizations
    python scripts/embed_index.py --org "نام سازمان"

Needs an embedding model in Ollama and ORGMIND_EMBED_MODEL in .env, e.g.

    ollama pull bge-m3
    ORGMIND_EMBED_MODEL=bge-m3

Only chunks that have no vector yet (for this model) are processed, so it is safe
to run again after uploading new documents or changing the model.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orgmind import embeddings  # noqa: E402
from orgmind.database import initialize_database, list_organizations  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--org", default=None, help="organization name or id (default: all)")
    args = parser.parse_args()

    if not embeddings.is_enabled():
        print("ORGMIND_EMBED_MODEL تنظیم نشده است؛ مثلاً در .env بنویس: ORGMIND_EMBED_MODEL=bge-m3")
        return 1

    initialize_database()
    organizations = list_organizations()
    if args.org:
        organizations = [o for o in organizations if args.org in (o["id"], o["name"])]
        if not organizations:
            print(f"سازمان پیدا نشد: {args.org}")
            return 1

    total = 0
    for org in organizations:
        print(f"\n== {org['name']}")
        try:
            done = embeddings.embed_pending(
                org["id"],
                progress=lambda d, t: print(f"  {d}/{t}", end="\r", flush=True),
            )
        except Exception as exc:
            print(f"\n  خطا: {exc}")
            return 1
        print(f"  {done} قطعه جدید بردارسازی شد.        ")
        total += done
    print(f"\nمجموع: {total} قطعه.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
