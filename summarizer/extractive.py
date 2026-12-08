"""Stage 1: pick the most important, non-repeating sentences from many documents.

pipeline:  sentences -> embed -> similarity graph -> TextRank score -> MMR selection
"""

from dataclasses import dataclass

import numpy as np

from summarizer.text_utils import Sentence, prepare_sentences


@dataclass(frozen=True)
class Picked:
    sentence: Sentence
    score: float  # TextRank importance (0..1, relative)


def similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Cosine similarity between every pair (vectors are unit length)."""
    return vectors @ vectors.T


def textrank_scores(sim: np.ndarray, damping: float = 0.85, iters: int = 100, tol: float = 1e-6) -> np.ndarray:
    """PageRank on the sentence graph: a sentence is important if many important
    sentences are similar to it. Edge weight = cosine similarity."""
    n = len(sim)
    if n == 0:
        return np.zeros(0)
    weights = np.clip(sim, 0.0, None)
    np.fill_diagonal(weights, 0.0)  # a sentence does not vote for itself
    row_sums = weights.sum(axis=1, keepdims=True)
    # rows with no edges (isolated sentences) spread their vote evenly
    transition = np.where(row_sums > 0, weights / np.where(row_sums == 0, 1, row_sums), 1.0 / n)
    rank = np.full(n, 1.0 / n)
    for _ in range(iters):
        new = (1 - damping) / n + damping * transition.T @ rank
        if np.abs(new - rank).sum() < tol:
            rank = new
            break
        rank = new
    return rank / rank.max()


def mmr_select(
    scores: np.ndarray,
    sim: np.ndarray,
    lengths: list[int],
    max_words: int = 600,
    max_sentences: int = 20,
    lam: float = 0.7,
    sim_threshold: float = 0.8,
    doc_ids: list[int] | None = None,
    coverage_bonus: float = 0.15,
) -> list[int]:
    """Maximal Marginal Relevance: pick the sentence with the best
        lam * importance - (1 - lam) * (similarity to what is already chosen)
    and never take one that is almost a copy (similarity >= sim_threshold).

    Plain MMR removes repetition but gives no guarantee that every document is
    represented: once the shared fact is taken, the remaining low-scoring
    sentences are near ties and the first document wins all of them. The
    coverage bonus breaks those ties in favour of documents not yet used, which
    is what makes this a multi-document summariser rather than a
    single-document one run on concatenated text.
    """
    chosen: list[int] = []
    used_words = 0
    covered: set[int] = set()
    candidates = set(range(len(scores)))
    while candidates and len(chosen) < max_sentences:
        best, best_val = None, -np.inf
        for i in candidates:
            redundancy = max((sim[i, j] for j in chosen), default=0.0)
            if redundancy >= sim_threshold:
                continue
            value = lam * scores[i] - (1 - lam) * redundancy
            if doc_ids is not None and doc_ids[i] not in covered:
                value += coverage_bonus
            if value > best_val:
                best, best_val = i, value
        if best is None:
            break
        candidates.discard(best)
        if used_words + lengths[best] > max_words:
            continue  # too long for the remaining budget; try a shorter one
        chosen.append(best)
        used_words += lengths[best]
        if doc_ids is not None:
            covered.add(doc_ids[best])
    return chosen


def extract(
    docs: list[str],
    embedder,
    max_words: int = 600,
    max_sentences: int = 20,
    lam: float = 0.7,
    sim_threshold: float = 0.8,
    coverage_bonus: float = 0.15,
    use_mmr: bool = True,
) -> list[Picked]:
    """Return the selected sentences in reading order (document, then position)."""
    sentences = prepare_sentences(docs)
    if not sentences:
        return []
    vectors = embedder.embed([s.text for s in sentences])
    sim = similarity_matrix(vectors)
    scores = textrank_scores(sim)
    lengths = [len(s.text.split()) for s in sentences]

    if use_mmr:
        idx = mmr_select(
            scores, sim, lengths, max_words, max_sentences, lam, sim_threshold,
            doc_ids=[s.doc_id for s in sentences], coverage_bonus=coverage_bonus,
        )
    else:  # plain top-N by score: kept only to demonstrate the redundancy problem
        idx, used = [], 0
        for i in np.argsort(-scores):
            if len(idx) >= max_sentences or used + lengths[i] > max_words:
                continue
            idx.append(int(i))
            used += lengths[i]

    picked = [Picked(sentences[i], float(scores[i])) for i in idx]
    return sorted(picked, key=lambda p: (p.sentence.doc_id, p.sentence.position))
