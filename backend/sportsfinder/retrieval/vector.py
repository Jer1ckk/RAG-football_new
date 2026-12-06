"""Semantic (dense) retrieval: Sentence Transformers embeddings stored in ChromaDB.

Articles are split into chunks; each chunk is embedded and stored with its article id.
An article's score is the cosine similarity of its best-matching chunk.
"""

import json
import time
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import chromadb
import numpy as np

from sportsfinder.indexing.chunk import Chunk
from sportsfinder.retrieval.base import Hit

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
# bge models expect this prefix on queries (not on documents).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
COLLECTION = "chunks"


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 64):
        import torch
        from sentence_transformers import SentenceTransformer

        device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        self.name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = 512

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True
        )

    def embed_query(self, text: str) -> np.ndarray:
        prefix = QUERY_PREFIX if "bge" in self.name.lower() else ""
        return self.model.encode([prefix + text], normalize_embeddings=True, convert_to_numpy=True)[0]


class VectorRetriever:
    name = "vector"

    def __init__(self, directory: Path, embedder: Embedder):
        self.directory = directory
        self.embedder = embedder
        directory.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(directory / "chroma"))
        self.collection = self.client.get_or_create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )

    # ---- progress, so an interrupted build can resume ----
    @property
    def manifest_path(self) -> Path:
        return self.directory / "manifest.json"

    def manifest(self) -> dict:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {"method": self.name, "model": self.embedder.name, "count": 0, "chunks": 0, "max_article_id": 0}

    def _save_manifest(self, manifest: dict) -> None:
        manifest["built_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    def add(
        self,
        articles: Iterable[tuple[int, list[Chunk], dict]],
        batch_chunks: int = 2048,
        progress: Callable[[dict], None] | None = None,
    ) -> dict:
        """Embed and store chunks. Articles must arrive in increasing id order.

        Each item is (article_id, chunks, metadata). The manifest is updated after every
        batch, so a rerun can continue from manifest["max_article_id"].
        """
        manifest = self.manifest()
        if manifest.get("model", self.embedder.name) != self.embedder.name:
            raise ValueError(f"Index was built with {manifest['model']}, not {self.embedder.name}.")
        pending: list[tuple[Chunk, dict]] = []
        pending_articles: list[int] = []

        def flush() -> None:
            if not pending:
                return
            texts = [c.text for c, _ in pending]
            vectors = self.embedder.embed_documents(texts)
            self.collection.upsert(
                ids=[c.id for c, _ in pending],
                embeddings=vectors.tolist(),
                documents=texts,
                metadatas=[{**meta, "article_id": c.article_id, "chunk": c.index} for c, meta in pending],
            )
            manifest["count"] += len(pending_articles)
            manifest["chunks"] += len(pending)
            manifest["max_article_id"] = max(manifest["max_article_id"], pending_articles[-1])
            self._save_manifest(manifest)
            if progress:
                progress(manifest)
            pending.clear()
            pending_articles.clear()

        for article_id, chunks, metadata in articles:
            if article_id <= manifest["max_article_id"]:
                continue
            pending.extend((c, metadata) for c in chunks)
            pending_articles.append(article_id)
            if len(pending) >= batch_chunks:
                flush()
        flush()
        return manifest

    def search(self, query: str, k: int = 10) -> list[Hit]:
        total = self.collection.count()
        if total == 0 or not query.strip():
            return []
        # Ask for extra chunks so that k distinct articles remain after grouping.
        result = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query).tolist()],
            n_results=min(total, k * 5),
            include=["metadatas", "distances"],
        )
        best: dict[int, float] = {}
        for metadata, distance in zip(result["metadatas"][0], result["distances"][0]):
            article_id = int(metadata["article_id"])
            best[article_id] = max(best.get(article_id, -1.0), 1.0 - distance)  # cosine similarity
        ranked = sorted(best.items(), key=lambda item: (-item[1], item[0]))[:k]
        return [Hit(article_id, score, rank) for rank, (article_id, score) in enumerate(ranked, 1)]

    def best_passages(self, query: str, article_ids: list[int]) -> dict[int, str]:
        """For each article, the text of its chunk closest to the query (the passage RAG shows the LLM)."""
        if not article_ids or not query.strip():
            return {}
        result = self.collection.query(
            query_embeddings=[self.embedder.embed_query(query).tolist()],
            n_results=min(self.collection.count(), len(article_ids) * 8),
            where={"article_id": {"$in": [int(i) for i in article_ids]}},
            include=["metadatas", "documents"],
        )
        best: dict[int, str] = {}
        for metadata, document in zip(result["metadatas"][0], result["documents"][0]):
            best.setdefault(int(metadata["article_id"]), document)  # results arrive best first
        return best

    def chunks_for(self, chunk_ids: list[str]) -> dict[str, str]:
        """Chunk texts by id (used by RAG to build the LLM context)."""
        if not chunk_ids:
            return {}
        result = self.collection.get(ids=chunk_ids, include=["documents"])
        return dict(zip(result["ids"], result["documents"]))


def timed(progress_every: float = 30.0) -> Callable[[dict], None]:
    started = time.perf_counter()
    last = [0.0]

    def report(manifest: dict) -> None:
        now = time.perf_counter() - started
        if now - last[0] >= progress_every:
            last[0] = now
            print(f"  {manifest['count']:,} articles, {manifest['chunks']:,} chunks, "
                  f"up to id {manifest['max_article_id']}, {now / 60:.1f} min", flush=True)

    return report
