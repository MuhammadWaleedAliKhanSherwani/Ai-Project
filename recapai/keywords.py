"""Keyword & Entity Extraction: TF-IDF scoring + part-of-speech tagging.

TF-IDF is fitted over all lecture sentences (each sentence treated as a
document) so a term's weight reflects how characteristic it is of the lecture.
POS tags are chunked into noun phrases (adjective* noun+), which become the
candidate key terms; each phrase is scored by the TF-IDF weight of its words.
"""

from __future__ import annotations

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

    @property
    def key(self) -> str:
        return " ".join(lemmatize(w.lower()) for w in self.phrase.split())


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
        return result
