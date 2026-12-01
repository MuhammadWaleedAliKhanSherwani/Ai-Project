"""Summarization Engine: TextRank (Mihalcea & Tarau, 2004).

Sentences are nodes; edges are weighted by sentence similarity; a PageRank
iteration (NetworkX) scores each sentence; the top-k become the notes.

Three similarity functions are provided so they can be compared/tuned on
lecture text, following Barrios et al. (2016):
  * ``tfidf``   - cosine similarity of TF-IDF vectors
  * ``overlap`` - original TextRank word-overlap measure
  * ``bm25``    - BM25-style similarity (symmetrised); the default, since it
                  scored best on the COMP 360 evaluation (results/eval_report.md)
Baselines used in the evaluation plan (lede, random) live here too.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .preprocessing import Document

SIMILARITIES = ("tfidf", "overlap", "bm25")
DEFAULT_SIMILARITY = "bm25"


@dataclass
class RankedSentence:
    index: int  # position in the document
    text: str
    score: float


def similarity_matrix(doc: Document, method: str = DEFAULT_SIMILARITY) -> np.ndarray:
    n = len(doc)
    if n == 0:
        return np.zeros((0, 0))
    if method == "tfidf":
        vec = TfidfVectorizer(token_pattern=r"[^ ]+", lowercase=False)
        try:
            matrix = vec.fit_transform(doc.normalized_texts)
        except ValueError:  # empty vocabulary
            return np.zeros((n, n))
        sim = cosine_similarity(matrix)
    elif method == "overlap":
        sim = np.zeros((n, n))
        sets = [set(t) for t in doc.tokens]
        for i in range(n):
            for j in range(i + 1, n):
                common = len(sets[i] & sets[j])
                denom = math.log(len(doc.tokens[i]) + 1) + math.log(len(doc.tokens[j]) + 1)
                if common and denom > 0:
                    sim[i, j] = sim[j, i] = common / denom
    elif method == "bm25":
        sim = _bm25_matrix(doc.tokens)
    else:
        raise ValueError(f"Unknown similarity '{method}'. Choose from {SIMILARITIES}.")
    np.fill_diagonal(sim, 0.0)
    return sim


def _bm25_matrix(tokens: list[list[str]], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    n = len(tokens)
    avgdl = sum(len(t) for t in tokens) / max(n, 1)
    df = Counter(w for t in tokens for w in set(t))
    # BM25+ style IDF floor keeps weights non-negative (Barrios et al. use an epsilon floor)
    idf = {w: max(math.log((n - f + 0.5) / (f + 0.5) + 1.0), 1e-3) for w, f in df.items()}
    tfs = [Counter(t) for t in tokens]
    raw = np.zeros((n, n))
    for i in range(n):  # query sentence i against document sentence j
        for j in range(n):
            if i == j:
                continue
            dl = len(tokens[j])
            score = 0.0
            for w in set(tokens[i]):
                f = tfs[j].get(w, 0)
                if f:
                    score += idf[w] * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / max(avgdl, 1e-9)))
            raw[i, j] = score
    sim = (raw + raw.T) / 2.0
    if sim.max() > 0:
        sim = sim / sim.max()
    return sim


def textrank_scores(doc: Document, similarity: str = DEFAULT_SIMILARITY, damping: float = 0.85) -> list[float]:
    n = len(doc)
    if n == 0:
        return []
    if n == 1:
        return [1.0]
    sim = similarity_matrix(doc, similarity)
    graph = nx.from_numpy_array(sim)
    if graph.number_of_edges() == 0:
        return [1.0 / n] * n
    scores = nx.pagerank(graph, alpha=damping, weight="weight", max_iter=500, tol=1e-8)
    return [scores[i] for i in range(n)]


def rank_sentences(doc: Document, similarity: str = DEFAULT_SIMILARITY) -> list[RankedSentence]:
    """All sentences sorted by TextRank score (highest first)."""
    scores = textrank_scores(doc, similarity)
    ranked = [RankedSentence(i, doc.sentences[i], s) for i, s in enumerate(scores)]
    return sorted(ranked, key=lambda r: (-r.score, r.index))


def summarize(doc: Document, k: int = 5, similarity: str = DEFAULT_SIMILARITY,
              redundancy_threshold: float = 0.7) -> list[RankedSentence]:
    """Top-k TextRank sentences, skipping near-duplicates, returned in original order."""
    ranked = rank_sentences(doc, similarity)
    if not ranked:
        return []
    sim = similarity_matrix(doc, "tfidf") if redundancy_threshold < 1.0 else None
    chosen: list[RankedSentence] = []
    for cand in ranked:
        if len(chosen) >= k:
            break
        if sim is not None and any(sim[cand.index, c.index] >= redundancy_threshold for c in chosen):
            continue
        chosen.append(cand)
    return sorted(chosen, key=lambda r: r.index)


# ---- baselines (evaluation plan, Section 4) ---------------------------------

def lede_baseline(doc: Document, k: int = 5) -> list[RankedSentence]:
    return [RankedSentence(i, doc.sentences[i], 1.0) for i in range(min(k, len(doc)))]


def random_baseline(doc: Document, k: int = 5, seed: int | None = None) -> list[RankedSentence]:
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(doc)), min(k, len(doc))))
    return [RankedSentence(i, doc.sentences[i], 1.0) for i in idx]
