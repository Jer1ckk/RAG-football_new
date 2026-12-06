-- Near-duplicate protection (see backend/sportsfinder/dedup.py).
-- Apply, then run:  python -m sportsfinder.dedup backfill && python -m sportsfinder.dedup clean
-- and finally the UNIQUE index at the bottom.
ALTER TABLE articles
    ADD COLUMN title_key VARCHAR(500) NULL,
    ADD COLUMN content_hash CHAR(64) NULL,
    ADD KEY idx_title_key (title_key(191));

-- After `dedup clean` (MySQL allows many NULLs in a UNIQUE index, so short bodies stay allowed):
-- ALTER TABLE articles ADD UNIQUE KEY unique_content_hash (content_hash);
