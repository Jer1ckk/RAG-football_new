-- Apply to an existing articles table if normalized_url uses a nonbinary collation.
ALTER TABLE articles
    MODIFY normalized_url VARCHAR(700) CHARACTER SET utf8mb4 COLLATE utf8mb4_bin NOT NULL;
