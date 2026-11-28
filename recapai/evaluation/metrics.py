"""Self-implemented summarization metrics."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

_WORD = re.compile(r"[a-z0-9]+")


@dataclass
class PRF:
    precision: float
    recall: float
    f1: float

    def as_dict(self) -> dict:
        return {"precision": self.precision, "recall": self.recall, "f1": self.f1}


def _prf(overlap: float, sys_total: float, ref_total: float) -> PRF:
    p = overlap / sys_total if sys_total else 0.0
    r = overlap / ref_total if ref_total else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return PRF(p, r, f)


def _ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def rouge_n(system: str, reference: str, n: int = 1) -> PRF:
    """ROUGE-N (Lin, 2004) with clipped n-gram counts."""
    sys_ng = _ngrams(words(system), n)
    ref_ng = _ngrams(words(reference), n)
    overlap = sum((sys_ng & ref_ng).values())
    return _prf(overlap, sum(sys_ng.values()), sum(ref_ng.values()))


def normalize_sentence(s: str) -> str:
    return " ".join(words(s))


def sentence_overlap(system: list[str], reference: list[str]) -> PRF:
    """Precision / recall / F1 over exact selected-sentence matches."""
    sys_set = {normalize_sentence(s) for s in system}
    ref_set = {normalize_sentence(s) for s in reference}
    return _prf(len(sys_set & ref_set), len(sys_set), len(ref_set))
