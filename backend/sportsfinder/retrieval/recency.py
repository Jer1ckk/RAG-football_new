"""Optional recency boost: multiply a retriever's score by an exponential decay on article age.

    final = score * (floor + (1 - floor) * 0.5 ** (age_days / half_life_days))

The floor keeps old but highly relevant articles from vanishing entirely.
"""

from collections.abc import Callable
from datetime import datetime, timezone

from sportsfinder.retrieval.base import Hit, Retriever

PublishedLookup = Callable[[list[int]], dict[int, datetime | None]]


def decay(age_days: float, half_life_days: float, floor: float) -> float:
    return floor + (1 - floor) * 0.5 ** (max(age_days, 0.0) / half_life_days)


class RecencyRetriever:
    def __init__(
        self,
        inner: Retriever,
        published: PublishedLookup,
        half_life_days: float = 30.0,
        floor: float = 0.3,
        depth: int = 50,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc).replace(tzinfo=None),
    ):
        self.inner = inner
        self.name = f"{inner.name}+recency"
        self.published = published
        self.half_life_days = half_life_days
        self.floor = floor
        self.depth = depth  # rerank this many candidates from the inner retriever
        self.now = now

    def search(self, query: str, k: int = 10) -> list[Hit]:
        candidates = self.inner.search(query, max(self.depth, k))
        dates = self.published([h.article_id for h in candidates])
        now = self.now()
        rescored = []
        for hit in candidates:
            date = dates.get(hit.article_id)
            # Undated articles get the floor: no evidence they are recent.
            factor = decay((now - date).total_seconds() / 86400, self.half_life_days, self.floor) if date else self.floor
            rescored.append((hit.article_id, hit.score * factor))
        rescored.sort(key=lambda item: (-item[1], item[0]))
        return [Hit(article_id, score, rank) for rank, (article_id, score) in enumerate(rescored[:k], 1)]
