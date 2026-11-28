"""Quiz Generator: template-based fill-in-the-blank and short-answer questions
built from the top-ranked sentences and their extracted key terms.

Multiple-choice distractor generation is intentionally out of scope (see the
Milestone 2 report, Section 1)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .keywords import KeyTerm, KeywordExtractor
from .summarizer import RankedSentence

BLANK = "_____"


@dataclass
class Question:
    kind: str            # "fill_in_blank" | "short_answer"
    question: str
    answer: str
    source_sentence: str
    sentence_index: int

    def to_dict(self) -> dict:
        return asdict(self)


# Definition-style templates for short-answer questions. Each pattern captures
# a subject and the explanatory part; the template rewrites it as a question.
_SUBJ = r"(?P<subj>[A-Z][\w\s\-/()']{1,70}?)"
_SA_TEMPLATES: list[tuple[re.Pattern, str]] = [
    (re.compile(_SUBJ + r",?\s+(?:is|are)\s+defined\s+as\s+(?P<ans>.+)$"), "How is {subj} defined?"),
    (re.compile(_SUBJ + r",?\s+refers?\s+to\s+(?P<ans>.+)$"), "What does {subj} refer to?"),
    (re.compile(_SUBJ + r",?\s+(?:is|are)\s+used\s+(?:to|for)\s+(?P<ans>.+)$"), "What is {subj} used for?"),
    (re.compile(_SUBJ + r",?\s+(?:consists?|is\s+made\s+up)\s+of\s+(?P<ans>.+)$"), "What does {subj} consist of?"),
    (re.compile(_SUBJ + r",?\s+(?:allows?|enables?|lets)\s+(?P<ans>.+)$"), "What does {subj} allow or enable?"),
    (re.compile(_SUBJ + r",?\s+(?:works|operates)\s+by\s+(?P<ans>.+)$"), "How does {subj} work?"),
    (re.compile(_SUBJ + r",?\s+(?:is|are|was|were)\s+(?P<ans>(?:an?|the|one|two|a\s+type)\b.+)$"), "What is {subj}?"),
    (re.compile(_SUBJ + r",?\s+(?:means?)\s+(?P<ans>.+)$"), "What does {subj} mean?"),
]

_BAD_SUBJECT_START = re.compile(
    r"^(?:it|this|that|these|those|they|there|he|she|we|you|i|here|so|but|and|or|then|also|now)\b",
    re.IGNORECASE,
)


def _strip_end(text: str) -> str:
    return text.strip().rstrip(".!?;:").strip()


def make_fill_in_blank(sentence: RankedSentence, terms: list[KeyTerm]) -> Question | None:
    """Blank out the best key term that occurs exactly once in the sentence."""
    for term in terms:
        pattern = re.compile(rf"(?<![\w-]){re.escape(term.phrase)}(?![\w-])", re.IGNORECASE)
        matches = pattern.findall(sentence.text)
        if len(matches) != 1:
            continue
        blanked = pattern.sub(BLANK, sentence.text, count=1)
        # need enough remaining context for the blank to be answerable
        remaining = re.sub(re.escape(BLANK), "", blanked)
        if len(re.findall(r"[A-Za-z]{3,}", remaining)) < 4:
            continue
        return Question("fill_in_blank", blanked, matches[0], sentence.text, sentence.index)
    return None


def make_short_answer(sentence: RankedSentence, terms: list[KeyTerm]) -> Question | None:
    text = _strip_end(sentence.text)
    # drop a leading discourse phrase like "In short," / "Basically,"
    text = re.sub(r"^(?:in short|basically|essentially|in general|formally|simply put|in other words),\s*",
                  "", text, flags=re.IGNORECASE)
    text = text[:1].upper() + text[1:]
    for pattern, template in _SA_TEMPLATES:
        m = pattern.match(text)
        if not m:
            continue
        subj = m.group("subj").strip()
        ans = m.group("ans").strip()
        if _BAD_SUBJECT_START.match(subj) or len(subj.split()) > 8 or len(ans.split()) < 2:
            continue
        subj_q = subj if subj.isupper() or subj[:2].isupper() or _looks_proper(subj) else subj[0].lower() + subj[1:]
        return Question("short_answer", template.format(subj=subj_q), ans[0].upper() + ans[1:] + ".",
                        sentence.text, sentence.index)
    # fallback: concept-explanation question around the strongest key term
    if terms:
        term = terms[0]
        return Question(
            "short_answer",
            f"Briefly explain the following concept from the lecture: {term.phrase}.",
            sentence.text,
            sentence.text,
            sentence.index,
        )
    return None


def _looks_proper(phrase: str) -> bool:
    words = phrase.split()
    return len(words) > 1 and all(w[:1].isupper() for w in words)


def generate_quiz(notes: list[RankedSentence], extractor: KeywordExtractor,
                  max_questions: int = 10, include_short_answer: bool = True) -> list[Question]:
    """One fill-in-the-blank per note sentence, plus short-answer questions,
    ordered by the sentence's TextRank importance."""
    by_importance = sorted(notes, key=lambda s: -s.score)
    fib: list[Question] = []
    sa: list[Question] = []
    used_answers: set[str] = set()
    for sent in by_importance:
        terms = [t for t in extractor.phrases_in_sentence(sent.index) if t.phrase.lower() not in used_answers]
        q = make_fill_in_blank(sent, terms)
        if q:
            fib.append(q)
            used_answers.add(q.answer.lower())
        if include_short_answer:
            s = make_short_answer(sent, terms)
            if s:
                sa.append(s)
    # prefer template-based short answers over the generic fallback
    sa.sort(key=lambda q: q.question.startswith("Briefly explain"))
    # interleave so both question types are represented
    quiz: list[Question] = []
    i = j = 0
    while len(quiz) < max_questions and (i < len(fib) or j < len(sa)):
        if i < len(fib):
            quiz.append(fib[i]); i += 1
        if len(quiz) < max_questions and j < len(sa):
            quiz.append(sa[j]); j += 1
    return quiz
