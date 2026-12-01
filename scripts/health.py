"""Check Ollama, the models, Tesseract and the data directory in one go.

    python scripts/health.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orgmind.health import run_health_checks  # noqa: E402


def main() -> int:
    failed = 0
    for check in run_health_checks():
        mark = {True: "[ OK ]", False: "[FAIL]", None: "[ -- ]"}[check["ok"]]
        print(f"{mark} {check['name']}: {check['detail']}")
        failed += check["ok"] is False
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
