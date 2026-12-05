"""Split articles into overlapping word windows for embedding.

Each chunk starts with the article title so it keeps its context when read alone
(by the embedding model now, and by the LLM in RAG later).
"""

from dataclasses import dataclass

CHUNK_WORDS = 250
OVERLAP_WORDS = 50


@dataclass(frozen=True)
class Chunk:
    article_id: int
    index: int  # position within the article, from 0
    text: str

    @property
    def id(self) -> str:
        return f"{self.article_id}-{self.index}"


def chunk_article(
    article_id: int, title: str, content: str, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS
) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    words = content.split()
    step = size - overlap
    starts = range(0, max(len(words) - overlap, 1), step)
    return [
        Chunk(article_id, i, f"{title.strip()}\n{' '.join(words[start:start + size])}".strip())
        for i, start in enumerate(starts)
    ]
