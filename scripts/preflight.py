"""Check, before a demo, that the whole chain works (Ollama, model, sample data, a real answer).

    python scripts/preflight.py
    python scripts/preflight.py --question "ماده ۵ آیین‌نامه استخدامی چه می‌گوید؟"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orgmind.preflight import DEFAULT_QUESTION, run_preflight  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    args = parser.parse_args()
    steps = run_preflight(args.question)
    failed = 0
    for step in steps:
        mark = {True: "[ OK ]", False: "[FAIL]", None: "[ -- ]"}[step["ok"]]
        print(f"{mark} {step['name']} ({step['seconds']}s): {step['detail']}")
        failed += step["ok"] is False
    print("\nآمادهٔ ارائه است." if not failed else "\nقبل از ارائه موارد [FAIL] را رفع کن.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
