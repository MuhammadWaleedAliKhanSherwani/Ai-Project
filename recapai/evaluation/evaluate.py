"""Run the evaluation plan over the self-annotated reference set.

Reference files live in ``data/eval/*.json``::

    {
      "id": "cs-search-transcript",
      "course": "COMP 360",
      "format": "transcript",            # transcript | slides | notes
      "source": "../samples/search_algorithms_transcript.txt",
      "annotator": "Maheen",
      "gold_sentences": ["...", "..."]   # 5-6 most important sentences
    }

``source`` is resolved relative to the JSON file (``text`` may be given inline
instead). Gold sentences are matched against the pipeline's own sentence split,
so create them with ``python -m recapai annotate <file>``.
"""

from __future__ import annotations

import csv
import json
import statistics
from dataclasses import dataclass
from pathlib import Path

from ..input_handler import clean_text, load_file
from ..keywords import KeywordExtractor
from ..preprocessing import preprocess
from ..quiz import generate_quiz
from ..summarizer import SIMILARITIES, lede_baseline, random_baseline, summarize
from .metrics import normalize_sentence, rouge_n, sentence_overlap

RANDOM_SEEDS = 25
RATINGS = {"as_is": "usable as-is", "minor": "usable with minor editing", "not_usable": "not usable"}


@dataclass
class Sample:
    id: str
    text: str
    gold: list[str]
    course: str = ""
    format: str = ""
    path: Path | None = None


def load_samples(eval_dir: str | Path) -> list[Sample]:
    eval_dir = Path(eval_dir)
    samples = []
    for f in sorted(eval_dir.glob("*.json")):
        meta = json.loads(f.read_text(encoding="utf-8"))
        if "text" in meta:
            text = meta["text"]
        else:
            text = load_file((f.parent / meta["source"]).resolve())
        samples.append(Sample(meta.get("id", f.stem), text, meta["gold_sentences"],
                              meta.get("course", ""), meta.get("format", ""), f))
    return samples


def _score(selected: list[str], gold: list[str]) -> dict:
    sys_text, ref_text = " ".join(selected), " ".join(gold)
    return {
        "rouge1": rouge_n(sys_text, ref_text, 1).as_dict(),
        "rouge2": rouge_n(sys_text, ref_text, 2).as_dict(),
        "sentence": sentence_overlap(selected, gold).as_dict(),
    }


def _mean_scores(scores: list[dict]) -> dict:
    out = {}
    for metric in scores[0]:
        out[metric] = {k: statistics.fmean(s[metric][k] for s in scores) for k in scores[0][metric]}
    return out


def evaluate_samples(samples: list[Sample], similarities=SIMILARITIES) -> dict:
    systems = [f"textrank-{s}" for s in similarities] + ["lede", "random"]
    per_sample = []
    warnings = []
    for sample in samples:
        doc = preprocess(clean_text(sample.text))
        norm_doc = {normalize_sentence(s) for s in doc.sentences}
        missing = [g for g in sample.gold if normalize_sentence(g) not in norm_doc]
        if missing:
            warnings.append(f"{sample.id}: {len(missing)} gold sentence(s) not found in the "
                            f"pipeline's sentence split (sentence-level P/R/F1 will be lower).")
        k = len(sample.gold)
        row = {"id": sample.id, "course": sample.course, "format": sample.format,
               "n_sentences": len(doc), "k": k, "systems": {}}
        for sim in similarities:
            sel = [s.text for s in summarize(doc, k=k, similarity=sim)]
            row["systems"][f"textrank-{sim}"] = _score(sel, sample.gold)
        row["systems"]["lede"] = _score([s.text for s in lede_baseline(doc, k)], sample.gold)
        rand = [_score([s.text for s in random_baseline(doc, k, seed)], sample.gold)
                for seed in range(RANDOM_SEEDS)]
        row["systems"]["random"] = _mean_scores(rand)
        per_sample.append(row)

    summary = {}
    if per_sample:
        for system in systems:
            summary[system] = _mean_scores([r["systems"][system] for r in per_sample])
    return {"n_samples": len(per_sample), "per_sample": per_sample, "mean": summary, "warnings": warnings}


def results_table(results: dict) -> str:
    header = ("| System | ROUGE-1 P | ROUGE-1 R | ROUGE-1 F1 | ROUGE-2 P | ROUGE-2 R | ROUGE-2 F1 "
              "| Sent. P | Sent. R | Sent. F1 |")
    lines = [header, "|" + "---|" * 10]
    for system, m in results["mean"].items():
        cells = [m[metric][k] for metric in ("rouge1", "rouge2", "sentence")
                 for k in ("precision", "recall", "f1")]
        lines.append(f"| {system} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")
    return "\n".join(lines)


def per_format_table(results: dict, system: str = "textrank-tfidf") -> str:
    groups: dict[str, list[dict]] = {}
    for row in results["per_sample"]:
        groups.setdefault(row["format"] or "unknown", []).append(row)
    lines = [f"| Format | Samples | {system} ROUGE-1 F1 | lede ROUGE-1 F1 | random ROUGE-1 F1 |",
             "|---|---|---|---|---|"]
    for fmt, rows in sorted(groups.items()):
        vals = [statistics.fmean(r["systems"][s]["rouge1"]["f1"] for r in rows)
                for s in (system, "lede", "random")]
        lines.append(f"| {fmt} | {len(rows)} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    return "\n".join(lines)


def paired_comparison(results: dict, metric: str = "rouge1", n_boot: int = 5000, seed: int = 0) -> list[dict]:
    """Per-sample ROUGE F1 difference of each TextRank variant against each
    baseline: win count, mean difference and a 95% paired bootstrap CI.
    With only 10-15 samples the CI shows whether a gap is more than noise."""
    import random

    rows = results["per_sample"]
    if not rows:
        return []
    rng = random.Random(seed)
    systems = [s for s in results["mean"] if s.startswith("textrank-")]
    out = []
    for system in systems:
        for base in ("lede", "random"):
            diffs = [r["systems"][system][metric]["f1"] - r["systems"][base][metric]["f1"] for r in rows]
            boots = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n_boot))
            out.append({"system": system, "baseline": base, "wins": sum(d > 0 for d in diffs),
                        "n": len(diffs), "mean_diff": statistics.fmean(diffs),
                        "ci_low": boots[int(0.025 * n_boot)], "ci_high": boots[int(0.975 * n_boot) - 1]})
    return out


def comparison_table(comparisons: list[dict]) -> str:
    lines = ["| System | vs | Wins | Mean ROUGE-1 F1 gain | 95% bootstrap CI | Significant? |",
             "|---|---|---|---|---|---|"]
    for c in comparisons:
        sig = "yes" if c["ci_low"] > 0 or c["ci_high"] < 0 else "no"
        lines.append(f"| {c['system']} | {c['baseline']} | {c['wins']}/{c['n']} | {c['mean_diff']:+.3f} "
                     f"| [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] | {sig} |")
    return "\n".join(lines)


def run_evaluation(eval_dir: str | Path, out_dir: str | Path | None = None) -> dict:
    samples = load_samples(eval_dir)
    if not samples:
        raise SystemExit(f"No reference files found in {eval_dir}")
    results = evaluate_samples(samples)
    results["comparisons"] = paired_comparison(results)
    annotators = sorted({json.loads(s.path.read_text(encoding="utf-8")).get("annotator", "") or "unspecified"
                         for s in samples if s.path})
    report = [
        "# RecapAI Summarization Evaluation", "",
        f"Reference samples: {results['n_samples']} (k = number of gold sentences per sample; "
        f"random baseline averaged over {RANDOM_SEEDS} seeds).", "",
        f"Annotator(s): {'; '.join(annotators)}.", "",
        "## Mean scores", "", results_table(results), "",
        "## Paired comparison against baselines (ROUGE-1 F1, per sample)", "",
        comparison_table(results["comparisons"]), "",
        "## By input format", "", per_format_table(results), "",
    ]
    if results["warnings"]:
        report += ["## Warnings", ""] + [f"- {w}" for w in results["warnings"]] + [""]
    report_md = "\n".join(report)
    if out_dir:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        (out / "eval_report.md").write_text(report_md, encoding="utf-8")
    results["report_md"] = report_md
    return results


# ---- quiz usability review ---------------------------------------------------

def export_quiz_review(eval_dir: str | Path, csv_path: str | Path, num_questions: int = 10) -> int:
    """Generate quizzes for every reference sample and write a CSV for manual
    rating. Fill the ``rating`` column with one of: as_is, minor, not_usable."""
    from ..pipeline import RecapAI

    rows = []
    for sample in load_samples(eval_dir):
        result = RecapAI(num_questions=num_questions).run(sample.text)
        for i, q in enumerate(result.quiz, 1):
            rows.append({"sample": sample.id, "q_no": i, "type": q.kind, "question": q.question,
                         "answer": q.answer, "source_sentence": q.source_sentence,
                         "rating": "", "comment": ""})
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["sample"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def quiz_review_report(csv_path: str | Path) -> str:
    with Path(csv_path).open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh)]
    rated = [r for r in rows if r.get("rating", "").strip() in RATINGS]
    if not rated:
        return "No rated questions found. Fill the 'rating' column with as_is / minor / not_usable."

    def breakdown(subset: list[dict]) -> str:
        n = len(subset)
        counts = {k: sum(r["rating"].strip() == k for r in subset) for k in RATINGS}
        usable = counts["as_is"] + counts["minor"]
        return (f"{n} | {counts['as_is']} ({counts['as_is']/n:.0%}) | {counts['minor']} ({counts['minor']/n:.0%}) "
                f"| {counts['not_usable']} ({counts['not_usable']/n:.0%}) | **{usable/n:.0%}**")

    lines = ["# RecapAI Quiz Usability Review", "",
             f"Rated {len(rated)} of {len(rows)} questions.", "",
             "| Question type | Rated | Usable as-is | Minor editing | Not usable | Usable total |",
             "|---|---|---|---|---|---|",
             f"| all | {breakdown(rated)} |"]
    for kind in ("fill_in_blank", "short_answer"):
        sub = [r for r in rated if r["type"] == kind]
        if sub:
            lines.append(f"| {kind} | {breakdown(sub)} |")
    return "\n".join(lines) + "\n"
