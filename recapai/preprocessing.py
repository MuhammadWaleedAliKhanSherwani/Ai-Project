"""Preprocessing Module: sentence tokenisation, stopword removal and
lemmatisation (NLTK), with regex fallbacks if NLTK data cannot be downloaded."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import nltk

_NLTK_PACKAGES = {
    "tokenizers/punkt_tab": "punkt_tab",
    "tokenizers/punkt": "punkt",
    "corpora/stopwords": "stopwords",
    "corpora/wordnet": "wordnet",
    "taggers/averaged_perceptron_tagger_eng": "averaged_perceptron_tagger_eng",
}

_FALLBACK_STOPWORDS = set(
    """a about above after again against all am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have having
    he her here hers herself him himself his how i if in into is it its itself just me more most my myself no
    nor not now of off on once only or other our ours ourselves out over own same she should so some such than
    that the their theirs them themselves then there these they this those through to too under until up very
    was we were what when where which while who whom why will with would you your yours yourself yourselves
    also may might must shall us one two""".split()
)

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-']*|\d+(?:\.\d+)?")


@lru_cache(maxsize=1)
def ensure_nltk_data() -> dict[str, bool]:
    """Make sure required NLTK resources exist; try to download them quietly.
    Returns a dict of which resources are available."""
    available = {}
    for resource, package in _NLTK_PACKAGES.items():
        try:
            nltk.data.find(resource)
            available[package] = True
        except LookupError:
            try:
                available[package] = bool(nltk.download(package, quiet=True))
                nltk.data.find(resource)
            except Exception:
                available[package] = False
    return available


@lru_cache(maxsize=1)
def stopwords() -> frozenset[str]:
    ensure_nltk_data()
    try:
        from nltk.corpus import stopwords as sw

        words = set(sw.words("english"))
    except LookupError:
        words = set()
    return frozenset(words | _FALLBACK_STOPWORDS)


@lru_cache(maxsize=1)
def _lemmatizer():
    ensure_nltk_data()
    try:
        from nltk.stem import WordNetLemmatizer

        lem = WordNetLemmatizer()
        lem.lemmatize("tests")  # triggers LookupError if wordnet missing
        return lem
    except LookupError:
        return None


def split_sentences(text: str) -> list[str]:
    """Split cleaned text into sentences."""
    ensure_nltk_data()
    try:
        sentences = nltk.sent_tokenize(text)
    except LookupError:
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text)
    # Punkt treats a lone letter + period as an initial ("... h of n. A* search is"),
    # which glues two sentences together; split those again.
    split: list[str] = []
    for s in sentences:
        split.extend(_INITIAL_SPLIT_RE.split(s))
    return [s.strip() for s in split if s and s.strip() and re.search(r"[A-Za-z]", s)]


_INITIAL_SPLIT_RE = re.compile(r"(?<=\s[a-z]\.)\s+(?=[A-Z][a-z*]|[A-Z]\*)")


def is_informative(sentence: str, min_words: int = 4) -> bool:
    """Reject slide debris that tokenises as a 'sentence': footers, ALL-CAPS
    headings, tic-tac-toe boards, equations, and short fragments."""
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", sentence)
    if len(words) < min_words:
        return False
    chars = [c for c in sentence if not c.isspace()]
    letters = sum(c.isalpha() for c in chars)
    if chars and letters / len(chars) < 0.6:
        return False
    alpha_words = [w for w in words if len(w) > 1]
    if alpha_words and sum(w.isupper() for w in alpha_words) / len(alpha_words) > 0.6:
        return False  # heading such as "ASSESSMENT / UNINFORMED + INFORMED SEARCH"
    stripped = sentence.strip()
    if stripped.endswith("?"):
        return False  # rhetorical / discussion question, not a statement to learn
    if _FORMULA_RE.search(stripped) or _TIMING_RE.match(stripped):
        return False  # "max(3, 2) = 3", "2 minutes: fill both MIN values"
    if not _has_verb(sentence):
        return False  # noun-only slide label: "Terminal state MAX turn MIN turn."
    return True


_FORMULA_RE = re.compile(r"=|\w\([^)]*\)\s*[=<>]")
_TIMING_RE = re.compile(r"^\d+\s*(?:[–-]\s*\d+\s*)?(?:minutes?|mins?|hours?)\b", re.IGNORECASE)


def _has_verb(sentence: str) -> bool:
    # The regex fallback in pos_tag() never produces verb tags, so without the
    # NLTK tagger this check would reject every sentence. Skip it in that case.
    if not ensure_nltk_data().get("averaged_perceptron_tagger_eng", False):
        return True
    tags = pos_tag(tokenize(sentence))
    return any(tag.startswith("VB") or tag == "MD" for _, tag in tags)


def tokenize(sentence: str) -> list[str]:
    return TOKEN_RE.findall(sentence)


def lemmatize(word: str) -> str:
    lem = _lemmatizer()
    if lem is None:
        # crude plural stripping fallback
        if len(word) > 4 and word.endswith("ies"):
            return word[:-3] + "y"
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            return word[:-1]
        return word
    return lem.lemmatize(word)


def normalize(sentence: str) -> list[str]:
    """Lowercase, drop stopwords / short tokens, lemmatise."""
    sw = stopwords()
    out = []
    for tok in tokenize(sentence):
        low = tok.lower().strip("'-")
        if len(low) < 2 or low in sw or low.isdigit():
            continue
        out.append(lemmatize(low))
    return out


def pos_tag(tokens: list[str]) -> list[tuple[str, str]]:
    ensure_nltk_data()
    try:
        return nltk.pos_tag(tokens)
    except LookupError:
        # fallback heuristic: capitalised / non-stopword tokens treated as nouns
        sw = stopwords()
        return [(t, "DT" if t.lower() in sw else "NN") for t in tokens]


@dataclass
class Document:
    """Preprocessed lecture: original sentences aligned with normalised tokens."""

    sentences: list[str]
    tokens: list[list[str]] = field(default_factory=list)

    @property
    def normalized_texts(self) -> list[str]:
        return [" ".join(t) for t in self.tokens]

    def __len__(self) -> int:
        return len(self.sentences)


def preprocess(text: str, min_tokens: int = 2) -> Document:
    """Split into sentences and normalise. Sentences with fewer than
    ``min_tokens`` content words, and slide debris rejected by
    :func:`is_informative` (titles, footers, equations), are dropped."""
    sentences, tokens = [], []
    for sent in split_sentences(text):
        if not is_informative(sent):
            continue
        toks = normalize(sent)
        if len(toks) >= min_tokens:
            sentences.append(sent)
            tokens.append(toks)
    return Document(sentences=sentences, tokens=tokens)
