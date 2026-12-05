CREATE TABLE IF NOT EXISTS articles (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    title VARCHAR(500) NOT NULL,
    content LONGTEXT NOT NULL,
    published_at DATETIME NULL,
    source VARCHAR(100) NOT NULL,
    url TEXT NOT NULL,
    normalized_url VARCHAR(700) COLLATE utf8mb4_bin NOT NULL,
    crawled_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY unique_normalized_url (normalized_url)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE IF NOT EXISTS crawl_state (
    source VARCHAR(100) PRIMARY KEY,
    latest_published_at DATETIME NULL,
    last_successful_crawl_at DATETIME NULL,
    status VARCHAR(16) NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
