"""Tests for real-slide handling (header/footer removal, debris filtering,
.docx input) and the short-answer template fixes."""

import zipfile

from recapai.input_handler import load_file, remove_repeated_lines
from recapai.preprocessing import is_informative, split_sentences
from recapai.quiz import make_short_answer
from recapai.summarizer import RankedSentence


def test_remove_repeated_lines_strips_headers_and_numbered_footers():
    topics = ["Game trees", "Minimax values", "Alpha pruning", "Move ordering", "Cutoff tests"]
    pages = [f"WEEK 04 / ADVERSARIAL SEARCH\n{t} are covered here.\nCOMP360 • FALL 2026 0{i}"
             for i, t in enumerate(topics, 1)]
    cleaned = remove_repeated_lines(pages)
    joined = "\n".join(cleaned)
    assert "WEEK 04" not in joined
    assert "FALL 2026" not in joined
    assert all(f"{t} are covered here." in page for t, page in zip(topics, cleaned))


def test_remove_repeated_lines_leaves_short_documents_alone():
    pages = ["Header\nA", "Header\nB"]
    assert remove_repeated_lines(pages) == pages


def test_is_informative_rejects_slide_debris():
    assert is_informative("Minimax assumes each player chooses the best available move.")
    assert not is_informative("MIN chooses 2.")                        # too short
    assert not is_informative("ASSESSMENT / UNINFORMED + INFORMED SEARCH QUIZ.")  # heading
    assert not is_informative("Which move would you choose here today?")  # question
    assert not is_informative("MAX chooses the left move: max(3, 2) = 3.")  # formula
    assert not is_informative("2 minutes: fill both MIN values, then choose a move.")  # timing
    assert not is_informative("Terminal state MAX turn MIN turn.")      # no verb


def test_single_letter_abbreviation_does_not_merge_sentences():
    text = "So f of n equals g of n plus h of n. A* search is optimal if the heuristic is admissible."
    sents = split_sentences(text)
    assert len(sents) == 2
    assert sents[1].startswith("A* search")


def test_docx_reader(tmp_path):
    xml = (
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
        "<w:p><w:r><w:t>Uniform-cost search expands the cheapest node.</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>It uses a priority </w:t></w:r><w:r><w:t>queue.</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    path = tmp_path / "reader.docx"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)
    text = load_file(path)
    assert "Uniform-cost search expands the cheapest node." in text
    assert "It uses a priority queue." in text


def _sa(text):
    return make_short_answer(RankedSentence(0, text, 1.0), [])


def test_short_answer_keeps_names_and_lowercases_articles():
    q = _sa("Boyce-Codd normal form is a stricter version of third normal form.")
    assert q.question == "What is Boyce-Codd normal form?"
    q = _sa("A functional dependency from X to Y means that rows agreeing on X agree on Y.")
    assert q.question == "What does a functional dependency from X to Y mean?"


def test_short_answer_defined_by_and_question_word_subjects():
    q = _sa("A search problem is defined by an initial state, actions and a goal test.")
    assert q.question == "How is a search problem defined?"
    assert _sa("What is a neural network.") is None


def test_what_does_template():
    from recapai.keywords import KeyTerm

    sent = RankedSentence(0, "A heuristic function estimates the cost of the cheapest path to the goal.", 1.0)
    q = make_short_answer(sent, [], [KeyTerm("heuristic function", 1.0, 0)])
    assert q.question == "What does a heuristic function do?"
    assert q.answer.startswith("Estimates the cost")
