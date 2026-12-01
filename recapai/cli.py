"""Command-line interface.

    python -m recapai recap data/samples/search_algorithms_transcript.txt
    python -m recapai recap lecture.pdf --notes 6 --questions 8 --format md -o recap.md
    python -m recapai annotate lecture.txt                       # list numbered sentences
    python -m recapai annotate lecture.txt --pick 2,5,9 -o data/eval/x.json
    python -m recapai evaluate                                   # ROUGE + baselines
    python -m recapai quiz-review export | report
    python -m recapai web                                        # browser UI
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EVAL_DIR = ROOT / "data" / "eval"
DEFAULT_RESULTS_DIR = ROOT / "results"


def _read_input(path: str) -> str:
    from .input_handler import load_file

    if path == "-":
        return sys.stdin.read()
    return load_file(path)


def cmd_recap(args) -> int:
    from .output import render
    from .pipeline import RecapAI

    text = _read_input(args.input)
    engine = RecapAI(num_notes=args.notes, num_questions=args.questions,
                     similarity=args.similarity, include_short_answer=not args.no_short_answer)
    result = engine.run(text)
    title = args.title or (Path(args.input).stem.replace("_", " ").title() if args.input != "-" else "Lecture Recap")
    out = render(result, args.format, title=title, show_answers=not args.no_answers)
    if args.output:
        Path(args.output).write_text(out, encoding="utf-8")
        print(f"Wrote {args.output}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(out)
    return 0


def cmd_annotate(args) -> int:
    from .input_handler import clean_text
    from .preprocessing import preprocess

    text = _read_input(args.input)
    doc = preprocess(clean_text(text))
    if not args.pick:
        sys.stdout.reconfigure(encoding="utf-8")
        for i, s in enumerate(doc.sentences, 1):
            print(f"[{i:>3}] {s}")
        print(f"\n{len(doc)} sentences. Re-run with --pick 1,4,7,... -o data/eval/<id>.json "
              "to save your 5-6 most important sentences as a reference.")
        return 0
    picks = [int(p) for p in args.pick.split(",") if p.strip()]
    bad = [p for p in picks if not 1 <= p <= len(doc)]
    if bad:
        print(f"Invalid sentence numbers: {bad}", file=sys.stderr)
        return 1
    out = Path(args.output or DEFAULT_EVAL_DIR / f"{Path(args.input).stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        source = Path(args.input).resolve().relative_to(out.parent.resolve(), walk_up=True).as_posix()
    except (TypeError, ValueError):
        source = str(Path(args.input).resolve())
    meta = {"id": Path(args.input).stem, "course": args.course or "", "format": args.format or "",
            "source": source, "annotator": args.annotator or "",
            "gold_sentences": [doc.sentences[p - 1] for p in picks]}
    out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(picks)} reference sentences to {out}")
    return 0


def cmd_evaluate(args) -> int:
    from .evaluation.evaluate import run_evaluation

    results = run_evaluation(args.eval_dir, args.out_dir)
    sys.stdout.reconfigure(encoding="utf-8")
    print(results["report_md"])
    if args.out_dir:
        print(f"Saved results to {args.out_dir}")
    return 0


def cmd_quiz_review(args) -> int:
    from .evaluation.evaluate import export_quiz_review, quiz_review_report

    csv_path = args.csv
    if args.action == "export":
        n = export_quiz_review(args.eval_dir, csv_path, num_questions=args.questions)
        print(f"Wrote {n} questions to {csv_path}. Fill the 'rating' column with "
              "as_is / minor / not_usable, then run: python -m recapai quiz-review report")
    else:
        report = quiz_review_report(csv_path)
        print(report)
        if args.out:
            Path(args.out).write_text(report, encoding="utf-8")
    return 0


def cmd_web(args) -> int:
    from .web import create_app

    app = create_app()
    print(f"RecapAI running at http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    from .summarizer import DEFAULT_SIMILARITY, SIMILARITIES

    p = argparse.ArgumentParser(prog="recapai", description="RecapAI: turn lecture text into notes and quizzes.")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("recap", help="Generate notes + quiz from a lecture file (.txt/.md/.pdf/.pptx/.docx or - for stdin)")
    r.add_argument("input")
    r.add_argument("-n", "--notes", type=int, default=None, help="number of note sentences (default: ~25%% of lecture)")
    r.add_argument("-q", "--questions", type=int, default=10)
    r.add_argument("-s", "--similarity", choices=SIMILARITIES, default=DEFAULT_SIMILARITY)
    r.add_argument("-f", "--format", choices=["text", "md", "json"], default="text")
    r.add_argument("-o", "--output")
    r.add_argument("--title")
    r.add_argument("--no-answers", action="store_true", help="omit the answer key")
    r.add_argument("--no-short-answer", action="store_true", help="fill-in-the-blank questions only")
    r.set_defaults(func=cmd_recap)

    a = sub.add_parser("annotate", help="List sentences / save gold reference sentences for evaluation")
    a.add_argument("input")
    a.add_argument("--pick", help="comma-separated sentence numbers to save as gold")
    a.add_argument("-o", "--output")
    a.add_argument("--course")
    a.add_argument("--format", choices=["transcript", "slides", "notes"])
    a.add_argument("--annotator")
    a.set_defaults(func=cmd_annotate)

    e = sub.add_parser("evaluate", help="ROUGE-1/2 + sentence P/R/F1 vs lede and random baselines")
    e.add_argument("--eval-dir", default=str(DEFAULT_EVAL_DIR))
    e.add_argument("--out-dir", default=str(DEFAULT_RESULTS_DIR))
    e.set_defaults(func=cmd_evaluate)

    qr = sub.add_parser("quiz-review", help="Export quiz questions for manual rating, or report usability")
    qr.add_argument("action", choices=["export", "report"])
    qr.add_argument("--csv", default=str(DEFAULT_RESULTS_DIR / "quiz_review.csv"))
    qr.add_argument("--eval-dir", default=str(DEFAULT_EVAL_DIR))
    qr.add_argument("-q", "--questions", type=int, default=10)
    qr.add_argument("--out", help="save the report markdown here")
    qr.set_defaults(func=cmd_quiz_review)

    w = sub.add_parser("web", help="Start the browser UI")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=5000)
    w.set_defaults(func=cmd_web)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
