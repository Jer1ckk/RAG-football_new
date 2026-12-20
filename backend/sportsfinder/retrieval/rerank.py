"""Second-stage reranking: a cross-encoder reads the query and each candidate's best passage together.

The first stage (hybrid) is fast but scores the query and the article separately. A cross-encoder is
slower and more precise, so it only re-orders the first stage's top `depth` results.
"""

from collections.abc import Callable

from sportsfinder.retrieval.base import Hit, Retriever

Passages = Callable[[str, list[int]], dict[int, str]]
Scorer = Callable[[str, list[str]], list[float]]


class CrossEncoderScorer:
    def __init__(self, model_name: str, batch_size: int = 32):
        import torch
        from sentence_transformers import CrossEncoder

        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.name = model_name
        self.batch_size = batch_size
        self.model = CrossEncoder(model_name, device=device, max_length=512)

    def __call__(self, query: str, texts: list[str]) -> list[float]:
        scores = self.model.predict([(query, t) for t in texts], batch_size=self.batch_size, show_progress_bar=False)
        return [float(s) for s in scores]


class RerankRetriever:
    def __init__(self, inner: Retriever, passages: Passages, scorer: Scorer, depth: int = 50):
        self.inner, self.passages, self.scorer, self.depth = inner, passages, scorer, depth
        self.name = f"{inner.name}+rerank"

    def search(self, query: str, k: int = 10) -> list[Hit]:
        candidates = self.inner.search(query, max(self.depth, k))
        if not candidates:
            return []
        head = candidates[: self.depth]
        texts = self.passages(query, [h.article_id for h in head])
        known = [h for h in head if texts.get(h.article_id)]
        scores = dict(zip([h.article_id for h in known],
                          self.scorer(query, [texts[h.article_id] for h in known]))) if known else {}
        ranked = sorted(known, key=lambda h: (-scores[h.article_id], h.rank))
        # Candidates without a passage, and those below the rerank depth, keep their first-stage order.
        rest = [h for h in candidates if h.article_id not in scores]
        lowest = min(scores.values(), default=0.0)
        ordered = [(h.article_id, scores[h.article_id]) for h in ranked] + [(h.article_id, lowest) for h in rest]
        return [Hit(a, s, rank) for rank, (a, s) in enumerate(ordered[:k], 1)]
