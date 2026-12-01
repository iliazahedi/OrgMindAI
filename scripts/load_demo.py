"""Load the built-in sample organization (fictional documents) for demos and tests.

    python scripts/load_demo.py

Safe to run repeatedly. The sample organization is named «سازمان نمونه (نمایشی)».
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orgmind import demo  # noqa: E402


def main() -> int:
    result = demo.load_demo(progress=lambda i, n, title: print(f"  [{i}/{n}] {title}"))
    print(f"\nسازمان نمونه آماده است: {result['created']} سند جدید، {result['skipped']} از قبل موجود.")
    print("پرسش‌های پیشنهادی:")
    for question in demo.SUGGESTED_QUESTIONS:
        print(f"  - {question}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
