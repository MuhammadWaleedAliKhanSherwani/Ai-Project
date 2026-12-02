"""End-to-end RecapAI pipeline (Figure 1 of the Milestone 2 report)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .input_handler import clean_text, load_file
from .keywords import KeyTerm, KeywordExtractor
from .preprocessing import Document, preprocess
from .quiz import Question, generate_quiz
from .summarizer import DEFAULT_SIMILARITY, RankedSentence, summarize


@dataclass
class RecapResult:
    notes: list[RankedSentence]
    key_terms: list[KeyTerm]
    quiz: list[Question]
    num_sentences: int
    similarity: str
    document: Document = field(repr=False)

    def to_dict(self) -> dict:
        return {
            "num_input_sentences": self.num_sentences,
            "similarity": self.similarity,
            "notes": [{"index": n.index, "text": n.text, "score": round(n.score, 5)} for n in self.notes],
            "key_terms": [{"term": t.phrase, "score": round(t.score, 4), "sentence_index": t.sentence_index,
                           "definition_index": t.definition_index}
                          for t in self.key_terms],
            "quiz": [q.to_dict() for q in self.quiz],
        }


class RecapAI:
    """Turn lecture text into notes (TextRank) and a quiz (TF-IDF + POS templates)."""

    def __init__(self, num_notes: int | None = None, num_questions: int = 10,
                 similarity: str = DEFAULT_SIMILARITY, num_key_terms: int = 10,
                 include_short_answer: bool = True, note_fraction: float | None = None):
        self.num_notes = num_notes
        self.note_fraction = note_fraction
        self.num_questions = num_questions
        self.similarity = similarity
        self.num_key_terms = num_key_terms
        self.include_short_answer = include_short_answer

    def _note_count(self, n_sentences: int) -> int:
        if self.num_notes:
            return self.num_notes
        if self.note_fraction:
            return max(2, min(25, round(n_sentences * self.note_fraction)))
        # default: ~25% of the lecture, clamped to 3..12 sentences
        return max(3, min(12, round(n_sentences * 0.25)))

    def run(self, text: str) -> RecapResult:
        cleaned = clean_text(text)
        doc = preprocess(cleaned)
        if len(doc) == 0:
            return RecapResult([], [], [], 0, self.similarity, doc)
        k = min(self._note_count(len(doc)), len(doc))
        notes = summarize(doc, k=k, similarity=self.similarity)
        extractor = KeywordExtractor(doc)
        key_terms = extractor.key_terms([n.index for n in notes], n=self.num_key_terms)
        quiz = generate_quiz(notes, extractor, max_questions=self.num_questions,
                             include_short_answer=self.include_short_answer)
        return RecapResult(notes, key_terms, quiz, len(doc), self.similarity, doc)

    def run_file(self, path: str | Path) -> RecapResult:
        return self.run(load_file(path))
