"""Create a starter question set from your own documents (no AI model needed).

    python scripts/make_eval.py --org "نام سازمان" --count 40

The questions are the rarest words of randomly chosen passages; the expected answer is
that passage's document and page. They are a regression baseline (is retrieval broken?
does stemming/hybrid help?), NOT a replacement for real questions written by users.
Then:   python scripts/evaluate.py --questions eval/questions.auto.json --compare
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orgmind.database import initialize_database, list_organizations  # noqa: E402
from orgmind.evaluation import make_known_item_questions  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--org", default=None)
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--words", type=int, default=4, help="words per question")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default=str(ROOT / "eval" / "questions.auto.json"))
    args = parser.parse_args()

    initialize_database()
    organizations = list_organizations()
    chosen = [o for o in organizations if args.org in (o["id"], o["name"])] if args.org else organizations
    if len(chosen) != 1:
        names = ", ".join(o["name"] for o in organizations) or "—"
        raise SystemExit(f"دقیقاً یک سازمان را با --org انتخاب کن. سازمان‌ها: {names}")
    questions = make_known_item_questions(
        chosen[0]["id"], count=args.count, words_per_question=args.words, seed=args.seed
    )
    if not questions:
        raise SystemExit("بخش کافی برای ساخت پرسش پیدا نشد؛ ابتدا اسناد را ثبت کن.")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(questions, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(questions)} پرسش در {out} نوشته شد.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
