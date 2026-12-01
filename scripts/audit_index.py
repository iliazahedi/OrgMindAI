"""Audit documents already stored in the OrgMind database.

Applies the same quality rules as ingestion to the *stored* chunks, so you can
find documents that were indexed before the quality gate existed (for example a
PDF whose "text" is only control characters and a watermark).

    python scripts/audit_index.py                  # report only
    python scripts/audit_index.py --delete-bad     # also delete unreadable documents

Data location follows ORGMIND_DATA_DIR (default: ./orgmind_data).
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orgmind.database import (  # noqa: E402
    database_connection,
    delete_document,
    initialize_database,
    list_documents,
    list_organizations,
)
from orgmind.quality import assess_units, classify_page, classify_unit  # noqa: E402


def stored_units(document_id: str, is_pdf: bool) -> list[dict]:
    """Rebuild per-page units from stored chunks."""
    with database_connection() as connection:
        rows = connection.execute(
            "SELECT page_number, section_label, content FROM chunks "
            "WHERE document_id = ? ORDER BY chunk_index",
            (document_id,),
        ).fetchall()

    grouped: dict = defaultdict(list)
    for row in rows:
        key = row["page_number"] if row["page_number"] is not None else row["section_label"]
        grouped[key].append(row["content"])

    units = []
    for key, texts in grouped.items():
        text = "\n".join(texts)
        unit = {"text": text}
        if is_pdf:
            unit["page_number"] = key
            unit["quality"] = classify_page(text)
        else:
            unit["section_label"] = key
            unit["quality"] = classify_unit(text)
        units.append(unit)
    return units


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--delete-bad", action="store_true",
                        help="delete documents whose verdict is 'unreadable' (asks for confirmation)")
    parser.add_argument("--yes", action="store_true", help="do not ask for confirmation")
    args = parser.parse_args()

    initialize_database()
    bad: list[tuple[str, dict, dict]] = []

    for org in list_organizations():
        print(f"\n== {org['name']}  ({org['id']})")
        for doc in list_documents(org["id"]):
            is_pdf = doc["file_extension"] == ".pdf"
            report = assess_units(stored_units(doc["id"], is_pdf))
            flag = {"ok": "OK ", "partial": "PARTIAL", "unreadable": "UNREADABLE"}[report["verdict"]]
            print(f"  [{flag:10}] {doc['title']}  pages/units={report['total']}  "
                  f"unreadable={len(report['bad_pages'])}  glued={len(report['suspect_pages'])}")
            if report["verdict"] == "unreadable":
                print(f"               reason: {report.get('reason')}")
                bad.append((org["id"], doc, report))

    if not bad:
        print("\nNo unreadable documents found.")
        return 0

    print(f"\n{len(bad)} unreadable document(s).")
    if not args.delete_bad:
        print("Re-run with --delete-bad to remove them (then re-upload after installing OCR).")
        return 1

    if not args.yes:
        answer = input("Delete them from the database and storage? [y/N] ").strip().lower()
        if answer != "y":
            print("Nothing deleted.")
            return 1

    for org_id, doc, _ in bad:
        removed = delete_document(org_id, doc["id"])
        if removed:
            Path(removed["stored_path"]).unlink(missing_ok=True)
            print(f"deleted: {doc['title']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
