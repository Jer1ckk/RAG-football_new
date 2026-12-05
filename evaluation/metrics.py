"""Ranked-retrieval evaluation metrics.

`ranking` is the list of article ids a system returned, best first.
`qrels` maps article id -> graded relevance (0 = not relevant, 1 = relevant, 2 = highly relevant).
Binary metrics treat any grade >= 1 as relevant.
"""

import math
from collections.abc import Mapping, Sequence


def _relevant(qrels: Mapping[int, int]) -> set[int]:
    return {doc for doc, grade in qrels.items() if grade > 0}


def precision_at_k(ranking: Sequence[int], qrels: Mapping[int, int], k: int) -> float:
    """Fraction of the top k that is relevant (missing positions count as not relevant)."""
    relevant = _relevant(qrels)
    return sum(doc in relevant for doc in ranking[:k]) / k


def recall_at_k(ranking: Sequence[int], qrels: Mapping[int, int], k: int) -> float:
    relevant = _relevant(qrels)
    if not relevant:
        return 0.0
    return sum(doc in relevant for doc in ranking[:k]) / len(relevant)


def average_precision(ranking: Sequence[int], qrels: Mapping[int, int], k: int | None = None) -> float:
    """Mean of precision at each rank where a relevant document appears, over all relevant documents."""
    relevant = _relevant(qrels)
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for rank, doc in enumerate(ranking[:k] if k else ranking, 1):
        if doc in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def reciprocal_rank(ranking: Sequence[int], qrels: Mapping[int, int], k: int | None = None) -> float:
    relevant = _relevant(qrels)
    for rank, doc in enumerate(ranking[:k] if k else ranking, 1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def dcg_at_k(gains: Sequence[int], k: int) -> float:
    """DCG = sum of (2^grade - 1) / log2(rank + 1), the exponential-gain form."""
    return sum((2 ** g - 1) / math.log2(rank + 1) for rank, g in enumerate(gains[:k], 1))


def ndcg_at_k(ranking: Sequence[int], qrels: Mapping[int, int], k: int) -> float:
    ideal = dcg_at_k(sorted(qrels.values(), reverse=True), k)
    if ideal == 0:
        return 0.0
    return dcg_at_k([qrels.get(doc, 0) for doc in ranking], k) / ideal


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0
