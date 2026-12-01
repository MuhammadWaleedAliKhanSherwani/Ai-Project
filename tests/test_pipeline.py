from pathlib import Path

import pytest

from recapai import RecapAI
from recapai.evaluation.evaluate import evaluate_samples, load_samples
from recapai.evaluation.metrics import rouge_n, sentence_overlap
from recapai.input_handler import clean_text
from recapai.preprocessing import preprocess
from recapai.quiz import BLANK
from recapai.summarizer import SIMILARITIES, lede_baseline, random_baseline, summarize

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = sorted((ROOT / "data" / "samples").glob("*.txt"))


def test_clean_text_turns_bullets_into_sentences():
    raw = "Title\n- first bullet point here\n- second bullet:\n* third one.\nwrapped line that\ncontinues here"
    out = clean_text(raw)
    assert "first bullet point here." in out
    assert "second bullet." in out
    assert "third one." in out
    assert "wrapped line that continues here." in out
    assert "-" not in out.split()


def test_preprocess_drops_stopwords_and_short_sentences():
    doc = preprocess("Hi. The heuristic function estimates the remaining cost to the goal.")
    assert len(doc) == 1
    assert "the" not in doc.tokens[0]
    assert "heuristic" in doc.tokens[0]


@pytest.mark.parametrize("similarity", SIMILARITIES)
def test_summarize_returns_k_sentences_in_document_order(similarity):
    doc = preprocess(clean_text(SAMPLES[0].read_text(encoding="utf-8")))
    notes = summarize(doc, k=5, similarity=similarity)
    assert len(notes) == 5
    assert [n.index for n in notes] == sorted(n.index for n in notes)
    assert all(n.text in doc.sentences for n in notes)


def test_baselines():
    doc = preprocess(clean_text(SAMPLES[0].read_text(encoding="utf-8")))
    assert [s.index for s in lede_baseline(doc, 3)] == [0, 1, 2]
    r1 = random_baseline(doc, 4, seed=1)
    assert len(r1) == 4 and r1 == random_baseline(doc, 4, seed=1)


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.stem)
def test_full_pipeline_on_samples(path):
    result = RecapAI(num_questions=8).run(path.read_text(encoding="utf-8"))
    assert 3 <= len(result.notes) <= 12
    assert result.key_terms
    assert 1 <= len(result.quiz) <= 8
    kinds = {q.kind for q in result.quiz}
    assert "fill_in_blank" in kinds
    for q in result.quiz:
        if q.kind == "fill_in_blank":
            assert BLANK in q.question
            assert q.question.replace(BLANK, q.answer) == q.source_sentence
    data = result.to_dict()
    assert set(data) >= {"notes", "key_terms", "quiz"}


def test_empty_input():
    result = RecapAI().run("   ")
    assert result.notes == [] and result.quiz == []


def test_rouge_and_overlap():
    assert rouge_n("the cat sat", "the cat sat", 1).f1 == pytest.approx(1.0)
    assert rouge_n("the cat", "a dog", 1).f1 == 0.0
    r2 = rouge_n("the cat sat on the mat", "the cat lay on the mat", 2)
    assert r2.precision == pytest.approx(3 / 5)
    prf = sentence_overlap(["A b.", "C d."], ["a b", "e f"])
    assert prf.precision == 0.5 and prf.recall == 0.5


def test_evaluation_runs_on_reference_set():
    if not any((ROOT / "data" / "lectures").glob("*.txt")):
        pytest.skip("lecture texts (data/lectures/) are kept local, not in the repository")
    samples = load_samples(ROOT / "data" / "eval")
    assert samples
    results = evaluate_samples(samples)
    assert results["warnings"] == []
    assert {"textrank-tfidf", "lede", "random"} <= set(results["mean"])
