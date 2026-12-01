"""Measure retrieval quality against a hand-made question set (no LLM needed).

    python scripts/evaluate.py --org "نام سازمان" --questions eval/questions.json

Each entry in the questions file:

    {
      "question": "مرخصی استحقاقی چند روز است؟",
      "expect": {                       # every key given must match the SAME chunk
        "title_contains": "آیین‌نامه",   # document title contains this
        "page": 4,                      # int or list of ints
        "section_contains": "ماده 5",   # section label contains this
        "text_contains": "24 روز"       # chunk text contains this (digits are unified)
      }
    }

Reports hit@1, hit@3, hit@k and MRR. Run it before and after every change to
chunking, normalization or ranking so you know whether the change really helped.

    --mode exact|stem|structure|hybrid   one retrieval strategy (default: stem)
    --compare                            run every available strategy side by side

``exact`` is the plain whole-word search of version 0.2, ``stem`` adds light Persian
stemming, ``structure`` also returns whole articles / continuations / cited articles,
``hybrid`` also uses semantic search (needs ORGMIND_EMBED_MODEL).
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
from orgmind.evaluation import build_retrievers, evaluate_questions, matches  # noqa: E402,F401


def resolve_org(value: str | None) -> str:
    organizations = list_organizations()
    if not organizations:
        raise SystemExit("هیچ سازمانی در پایگاه داده نیست.")
    if value is None:
        if len(organizations) == 1:
            return organizations[0]["id"]
        names = ", ".join(o["name"] for o in organizations)
        raise SystemExit(f"چند سازمان وجود دارد؛ با --org یکی را انتخاب کن: {names}")
    for org in organizations:
        if value in (org["id"], org["name"]):
            return org["id"]
    raise SystemExit(f"سازمان پیدا نشد: {value}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions.json"))
    parser.add_argument("--org", default=None, help="organization name or id")
    parser.add_argument("--k", type=int, default=5, help="how many results to retrieve")
    parser.add_argument("--verbose", action="store_true", help="show retrieved chunks for failures")
    parser.add_argument("--mode", default="stem", help="exact | stem | structure | hybrid")
    parser.add_argument("--compare", action="store_true", help="compare all available strategies")
    args = parser.parse_args()

    initialize_database()
    org_id = resolve_org(args.org)
    questions_path = Path(args.questions)
    if not questions_path.exists():
        raise SystemExit(
            f"فایل پرسش‌ها پیدا نشد: {questions_path}\n"
            "نمونه را کپی کن و با پرسش‌های خودت پر کن:\n"
            "  Copy-Item eval\\questions.example.json eval\\questions.json\n"
            "یا پرسش‌های پایهٔ خودکار بساز:  python scripts\\make_eval.py --org \"نام سازمان\""
        )
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    questions = [q for q in questions if "question" in q and "expect" in q]
    if not questions:
        raise SystemExit("فایل پرسش‌ها خالی است یا قالب درست ندارد.")

    retrievers = build_retrievers(org_id, k=args.k)
    if args.compare:
        print(f"{'mode':10} {'hit@1':>6} {'hit@3':>6} {'hit@' + str(args.k):>6} {'MRR':>6}")
        for name, retrieve in retrievers.items():
            m = evaluate_questions(questions, retrieve, args.k)
            print(f"{name:10} {m['hit@1']:6.2f} {m['hit@3']:6.2f} {m[f'hit@{args.k}']:6.2f} {m['mrr']:6.2f}")
        if "hybrid" not in retrievers:
            print("\n(hybrid در دسترس نیست: ORGMIND_EMBED_MODEL تنظیم نشده)")
        return 0

    if args.mode not in retrievers:
        raise SystemExit(f"حالت «{args.mode}» در دسترس نیست. حالت‌ها: {', '.join(retrievers)}")
    metrics = evaluate_questions(questions, retrievers[args.mode], args.k)
    for item in metrics["details"]:
        rank = item["rank"]
        print(f"[{(f'hit@{rank}' if rank else 'MISS'):7}] {item['question']}")
        if rank is None and args.verbose:
            for i, c in enumerate(item["results"], 1):
                print(f"            {i}. {c['title']} p{c.get('page_number')} "
                      f"{c.get('section_label') or ''} :: {c['content'][:60]!r}")
    print(f"\nmode={args.mode}  questions={metrics['questions']}  hit@1={metrics['hit@1']:.2f}  "
          f"hit@3={metrics['hit@3']:.2f}  hit@{args.k}={metrics[f'hit@{args.k}']:.2f}  MRR={metrics['mrr']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
