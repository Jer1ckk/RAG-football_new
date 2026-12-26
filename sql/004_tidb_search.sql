-- TiDB Cloud only: passage table for hosted search (SEARCH_BACKEND=tidb).
-- Run after 001-003, in the TiDB Cloud SQL editor or with the mysql client.
-- Full-text search needs a TiDB Cloud Starter cluster in a region that offers it
-- (AWS Singapore, Tokyo, Oregon, N. Virginia or Frankfurt at the time of writing).

CREATE TABLE IF NOT EXISTS chunks (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    article_id BIGINT NOT NULL,
    chunk_index INT NOT NULL,
    text TEXT NOT NULL,
    embedding VECTOR(384) NOT NULL,   -- BAAI/bge-small-en-v1.5, normalized
    UNIQUE KEY unique_article_chunk (article_id, chunk_index),
    KEY idx_article (article_id)
) DEFAULT CHARSET=utf8mb4;

-- Approximate nearest-neighbour index for VEC_COSINE_DISTANCE (HNSW).
-- Both indexes live in TiDB's columnar replica (TiFlash), created here on demand.
ALTER TABLE chunks ADD VECTOR INDEX idx_embedding ((VEC_COSINE_DISTANCE(embedding))) USING HNSW ADD_COLUMNAR_REPLICA_ON_DEMAND;

-- Full-text index for FTS_MATCH_WORD, ranked by BM25. Each passage begins with its article title.
ALTER TABLE chunks ADD FULLTEXT INDEX idx_text (text) WITH PARSER STANDARD ADD_COLUMNAR_REPLICA_ON_DEMAND;

-- If either ALTER fails, check the current syntax in the TiDB docs ("Vector Search Index" and
-- "Full-Text Search with SQL"); both features are still evolving on TiDB Cloud Starter.
