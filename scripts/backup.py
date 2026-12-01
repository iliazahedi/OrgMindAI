"""Back up and restore the whole knowledge base (database + uploaded files).

    python scripts/backup.py create  [--out backups]
    python scripts/backup.py verify  backups/orgmind-backup-20261113-101500.zip
    python scripts/backup.py restore backups/orgmind-backup-....zip [--force]

``create`` is safe while the app is running. ``restore`` refuses to touch existing data
unless ``--force`` is given; then the old data is moved to a ``before-restore-*`` folder
inside the data directory, never deleted. Stop the app before restoring.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orgmind import backup  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("--out", default="backups")
    sub.add_parser("verify").add_argument("zip")
    restore = sub.add_parser("restore")
    restore.add_argument("zip")
    restore.add_argument("--force", action="store_true")
    args = parser.parse_args()

    try:
        if args.command == "create":
            path = backup.create_backup(args.out)
            manifest = backup.verify_backup(path)
            print(f"پشتیبان ساخته و بررسی شد: {path}")
            print(f"  سازمان: {manifest['organizations']}  سند: {manifest['documents']}  بخش: {manifest['chunks']}  فایل: {manifest['stored_files']}")
        elif args.command == "verify":
            manifest = backup.verify_backup(args.zip)
            print(f"پشتیبان سالم است ({manifest['created_at']}، نسخهٔ {manifest['orgmind_version']}).")
        else:
            manifest = backup.restore_backup(args.zip, force=args.force)
            print(f"بازیابی انجام شد ({manifest['documents']} سند). برنامه را دوباره اجرا کن.")
    except (backup.BackupError, FileExistsError) as exc:
        raise SystemExit(str(exc)) from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
