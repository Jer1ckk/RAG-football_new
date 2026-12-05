"""Hybrid retrieval with Reciprocal Rank Fusion (Cormack et al., 2009).

    RRF(d) = sum over retrievers r of 1 / (k + rank_r(d))

Only ranks are used, so BM25 scores (unbounded) and cosine similarities (-1..1)
can be combined without normalizing them.
"""

from sportsfinder.retrieval.base import Hit, Retriever

RRF_K = 60


def reciprocal_rank_fusion(rankings: list[list[Hit]], k: int = RRF_K) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for hits in rankings:
        for hit in hits:
            scores[hit.article_id] = scores.get(hit.article_id, 0.0) + 1.0 / (k + hit.rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    name = "hybrid"

    def __init__(self, retrievers: list[Retriever], depth: int = 100, rrf_k: int = RRF_K):
        self.retrievers = retrievers
        self.depth = depth  # how many results to take from each retriever before fusing
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 10) -> list[Hit]:
        depth = max(self.depth, k)
        fused = reciprocal_rank_fusion([r.search(query, depth) for r in self.retrievers], self.rrf_k)
        return [Hit(article_id, score, rank) for rank, (article_id, score) in enumerate(fused[:k], 1)]
