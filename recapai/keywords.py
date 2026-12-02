"""Keyword & Entity Extraction: TF-IDF scoring + part-of-speech tagging.

TF-IDF is fitted over all lecture sentences (each sentence treated as a
document) so a term's weight reflects how characteristic it is of the lecture.
POS tags are chunked into noun phrases (adjective* noun+), which become the
candidate key terms; each phrase is scored by the TF-IDF weight of its words.

Each key term is then given a definition *taken from the lecture itself*: the
sentence where the lecturer defines it ("A heuristic is a function that...",
"... is called round robin"), found with definition patterns. No outside
dictionary or language model is used, so the definition is always in the
lecture's own sense of the word; if no sentence matches, the term keeps only the
sentence it came from.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import nltk
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .preprocessing import Document, lemmatize, pos_tag, stopwords, tokenize

# Noun-phrase grammar: optional adjectives / nouns followed by one or more nouns,
# also allowing hyphenated or proper nouns.
_NP_GRAMMAR = r"""
    NP: {<JJ.*|VBN|VBG>*<NN.*>+}
"""
_CHUNKER = nltk.RegexpParser(_NP_GRAMMAR)

_GENERIC_NOUNS = {
    "thing", "things", "way", "ways", "example", "examples", "lot", "kind", "type", "types",
    "part", "parts", "case", "cases", "lecture", "today", "class", "slide", "slides", "number",
    "something", "anything", "everything", "student", "students", "question", "questions",
    "point", "idea", "time", "use", "fact", "term", "terms", "week", "lot", "bit", "end", "step",
}


@dataclass
class KeyTerm:
    phrase: str           # surface form as it appears in the sentence
    score: float
    sentence_index: int   # document index of the sentence it came from
    definition_index: int | None = None  # sentence where the lecture defines it, if any

    @property
    def key(self) -> str:
        return " ".join(lemmatize(w.lower()) for w in self.phrase.split())


# Definition patterns: (template, weight). ``T`` is replaced by the term (optional
# article or quote before it, optional plural ending after it). The strongest
# match wins; on a tie, the earliest sentence (where a term is usually introduced).
_DEF_PATTERNS: list[tuple[str, float]] = [
    # explicit definitions
    (r"\bT\s+(?:is|are)\s+(?:formally\s+|simply\s+|basically\s+)?defined\s+(?:as|by)\b", 5),
    (r"\b(?:we\s+)?define\s+T\s+as\b", 5),
    (r"\bby\s+T\s*,?\s+we\s+mean\b", 5),
    (r"\bT\s+(?:refers?\s+to|means|stands\s+for|denotes)\b", 4),
    (r"^T\s+(?:[\w,]+\s+){1,4}?(?:means|refers\s+to)\b", 3),  # "A functional dependency from X to Y means..."
    (r"\b(?:is|are|be)\s+(?:called|known\s+as|referred\s+to\s+as|termed)\s+T\b", 4),
    (r"\bwe\s+call\s+(?:this|that|it|these|them)\s+T\b", 4),
    (r"\bT\s+(?:happens|occurs|arises)\s+(?:when|if)\b", 4),
    (r"^T\s*[:–—]\s+\S", 4),  # "Heuristic: an estimate of..."
    (r"^T\s*(?:\([^)]{1,40}\)\s*)?(?:is|are)\s+(?:a|an|any|one)\b", 4),
    (r"\bT\s*(?:\([^)]{1,40}\)\s*)?(?:is|are)\s+(?:known\s+as|called)\b", 3),
    (r"\bT\s*(?:\([^)]{1,40}\)\s*)?(?:is|are)\s+(?:a|an)\s+(?!lot\b|few\b|bit\b|good\b|great\b|big\b|bad\b|nice\b|little\b)", 3),
    (r"\bis\s+in\s+T\s+(?:if|when)\b", 3),  # "A relation is in first normal form if..."
    (r"^T\s*(?:\([^)]{1,40}\)\s*)?(?:is|are)\s+(?:when|where|how|what|used\s+to|the\s+(?:process|idea|set|study|technique|method|way|measure|ability))\b", 3),
    (r"\bT\s*,\s+(?:which|that)\s+(?:is|are)\s+(?:a|an)\b", 2),
    # the term opens the sentence as its subject: "Breadth-first search expands..."
    (r"^T\s+(?:\([^)]{1,40}\)\s+)?(?!(?:is|are|was|were|has|its|this|thus|as|less|unless|always|across|plus|versus|vs)\b)"
     r"(?:[a-z]+s|uses?|keeps?|gives?|finds?|helps?|lets?|picks?|works?)\b", 1),
]
_MIN_DEF_WORDS, _MAX_DEF_WORDS = 5, 60


def _term_regex(phrase: str) -> str:
    """Regex for a key term: words separated by spaces or hyphens, the last word
    optionally plural, with an optional article in front."""
    words = [re.escape(w) for w in re.split(r"[\s-]+", phrase.strip()) if w]
    if not words:
        return r"(?!)"
    last = words[-1]
    if last.endswith("s"):
        last = last[:-1] + r"s?"  # match the singular too
    words[-1] = last + r"(?:s|es)?"
    return r"(?:(?:a|an|the)\s+)?[\"\u201c']?" + r"[\s-]+".join(words) + r"[\"\u201d']?"


def find_definition(phrase: str, sentences: list[str]) -> int | None:
    """Index of the sentence that best defines ``phrase`` (strongest pattern;
    earliest sentence on a tie), or None if the lecture never defines it."""
    term = _term_regex(phrase)
    compiled = [(re.compile(t.replace("T", term), re.IGNORECASE), w) for t, w in _DEF_PATTERNS]
    best: tuple[float, int] | None = None
    for i, sentence in enumerate(sentences):
        n_words = len(sentence.split())
        if not _MIN_DEF_WORDS <= n_words <= _MAX_DEF_WORDS or sentence.rstrip().endswith("?"):
            continue
        text = sentence.strip()
        for rx, weight in compiled:
            m = rx.search(text)
            if m:
                # a definition usually opens with the term; prefer that
                score = weight + (1 if m.start() < 25 else 0)
                if best is None or score > best[0]:
                    best = (score, i)
                break
    return best[1] if best else None


class KeywordExtractor:
    def __init__(self, doc: Document):
        self.doc = doc
        self.word_scores: dict[str, float] = {}
        if len(doc) == 0:
            return
        vec = TfidfVectorizer(token_pattern=r"[^ ]+", lowercase=False, sublinear_tf=True)
        try:
            matrix = vec.fit_transform(doc.normalized_texts)
        except ValueError:
            return
        # document-level weight of each lemma = sum of its sentence-level TF-IDF weights
        totals = np.asarray(matrix.sum(axis=0)).ravel()
        if totals.max() > 0:
            totals = totals / totals.max()
        self.word_scores = dict(zip(vec.get_feature_names_out(), totals))

    def top_words(self, n: int = 15) -> list[tuple[str, float]]:
        return sorted(self.word_scores.items(), key=lambda kv: -kv[1])[:n]

    def phrases_in_sentence(self, index: int) -> list[KeyTerm]:
        """Candidate noun phrases in sentence ``index`` with TF-IDF scores."""
        sentence = self.doc.sentences[index]
        tokens = tokenize(sentence)
        if not tokens:
            return []
        tagged = pos_tag(tokens)
        tree = _CHUNKER.parse(tagged)
        sw = stopwords()
        terms: list[KeyTerm] = []
        seen = set()
        for subtree in tree.subtrees(filter=lambda t: t.label() == "NP"):
            words = [w for w, _ in subtree.leaves()]
            # trim stopwords / generic words at the edges
            while words and (words[0].lower() in sw or words[0].lower() in _GENERIC_NOUNS):
                words = words[1:]
            while words and (words[-1].lower() in sw or words[-1].lower() in _GENERIC_NOUNS):
                words = words[:-1]
            if not words or len(words) > 4:
                continue
            lemmas = [lemmatize(w.lower()) for w in words]
            content = [self.word_scores.get(l, 0.0) for l in lemmas if l not in sw]
            if not content or max(content) == 0:
                continue
            phrase = " ".join(words)
            if len(phrase) < 3 or phrase.lower() in seen:
                continue
            seen.add(phrase.lower())
            # sum rewards informative multi-word terms; mild length damping
            score = sum(content) / (1 + 0.25 * (len(content) - 1))
            terms.append(KeyTerm(phrase, float(score), index))
        return sorted(terms, key=lambda t: -t.score)

    def key_terms(self, sentence_indices: list[int], n: int = 10) -> list[KeyTerm]:
        """Best distinct key terms across the given sentences."""
        best: dict[str, KeyTerm] = {}
        for idx in sentence_indices:
            for term in self.phrases_in_sentence(idx):
                if term.key not in best or term.score > best[term.key].score:
                    best[term.key] = term
        ranked = sorted(best.values(), key=lambda t: -t.score)
        # drop terms that are sub-phrases of a higher-ranked term
        result: list[KeyTerm] = []
        for t in ranked:
            if any(f" {t.key} " in f" {r.key} " for r in result):
                continue
            result.append(t)
            if len(result) >= n:
                break
        for t in result:
            t.definition_index = find_definition(t.phrase, self.doc.sentences)
        return result
