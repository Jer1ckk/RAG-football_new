# SportsFinder

SportsFinder is a football news search engine with a question-answering feature, built for an Information Retrieval (IR) course. It crawls articles from GOAL and SoccerNews, stores them in MySQL, and lets you search them with four ranking methods. You can also ask a question and get a short answer, written by a language model, that cites the articles it used.

![Search page](docs/screenshot-search.png)

## Contents

1. [Project overview](#1-project-overview)
2. [Technologies used](#2-technologies-used)
3. [Project architecture](#3-project-architecture)
4. [Project structure](#4-project-structure)
5. [Main features](#5-main-features)
6. [Database design](#6-database-design)
7. [Installation and setup](#7-installation-and-setup)
8. [Environment variables](#8-environment-variables)
9. [API documentation](#9-api-documentation)
10. [How the application works](#10-how-the-application-works)
11. [Evaluation and results](#11-evaluation-and-results)
12. [Tests](#12-tests)
13. [Design decisions](#13-design-decisions)
14. [Known limitations](#14-known-limitations)
15. [Troubleshooting](#15-troubleshooting)
16. [Future improvements](#16-future-improvements)

## 1. Project overview

**The problem.** Keyword search misses articles that use different words ("keeper blunder" vs. "goalkeeping error"). Language models, on their own, can invent facts or repeat old news as if it were current. SportsFinder puts several search methods side by side so you can compare them, and only lets the language model answer from articles it has retrieved.

**Key features**

- Search with TF-IDF, BM25, vector (meaning-based) or hybrid ranking
- Ask a question and get an answer with numbered citations (retrieval-augmented generation, or RAG)
- Answers favour recent news, and the API offers an optional recency boost for search
- Automatic crawling and indexing while the app runs
- Duplicate and near-duplicate article detection
- An index explorer that shows how a word is stored in the search index (at `/explorer.html`)
- Answers that appear word by word as the model writes them, and no articles at all when the articles cannot answer the question
- An evaluation suite: 40 search queries, 991 graded articles, a hand-check by a person, a reranker test, and a 100-question comparison of three language models

**The collection** (19 December 2026): 51,388 articles published since 11 April 2025, of which 35,856 are from GOAL and 15,532 from SoccerNews. They are split into 142,049 passages. Another 1,830 duplicates were removed.

**Main results**

| Question | Result |
|---|---|
| Which search method is best? | Hybrid, with nDCG@10 of 0.736 (BM25 0.683, Vector 0.649, TF-IDF 0.533) |
| Can the AI's relevance grades be trusted? | Partly. A person agreed on relevant or not for 77.5% of a 102-pair sample. Hybrid stays first with the person's grades. |
| Does a reranker help? | No measurable gain, so it was left out |
| Which language model is best here? | `qwen3:8b`: as accurate as the smaller models, and the only one to refuse all 20 unanswerable questions |

**Some terms used below**

| Term | Meaning |
|---|---|
| TF-IDF, BM25 | Two ways to score keyword matches. Rare words count more than common ones. |
| Embedding | A list of numbers that represents the meaning of a text. Similar texts get similar numbers. |
| Vector search | Finding texts whose embeddings are close to the query's embedding. |
| Passage (chunk) | A 250-word piece of an article. Articles are split up before they are embedded. |
| RRF | Reciprocal Rank Fusion: merges several ranked lists using only each item's position. |
| RAG | Retrieve relevant passages first, then have a language model answer from them. |

**Where each course topic is in the code**

| Topic | Where |
|---|---|
| Crawling, URL cleaning, politeness | `backend/sportsfinder/crawler/` |
| Near-duplicate detection (shingles, Jaccard, fingerprints) | `backend/sportsfinder/dedup.py` |
| Text preprocessing (tokenizing, stopwords, stemming) | `backend/sportsfinder/indexing/preprocess.py` |
| Inverted index (df, idf, posting lists) | `backend/sportsfinder/indexing/inspect.py`, Index explorer page |
| TF-IDF and BM25 ranking | `backend/sportsfinder/retrieval/tfidf.py`, `bm25.py` |
| Dense retrieval with embeddings | `backend/sportsfinder/indexing/chunk.py`, `retrieval/vector.py` |
| Rank fusion (RRF, k = 60) | `backend/sportsfinder/retrieval/hybrid.py` |
| Recency as a ranking signal | `backend/sportsfinder/retrieval/recency.py` |
| Reranking with a cross-encoder (evaluation only) | `backend/sportsfinder/retrieval/rerank.py` |
| Retrieval-augmented generation with citations | `backend/sportsfinder/rag/` |
| Incremental indexing and freshness | `backend/sportsfinder/indexing/update.py`, `api/scheduler.py`, `api/freshness.py` |
| Evaluation (pooling, P@k, MAP, MRR, nDCG, kappa) | `evaluation/` |

## 2. Technologies used

| Category | Technology | Used for |
|---|---|---|
| **Frontend** | HTML, CSS, plain JavaScript modules | Four static pages. No framework and no build step. |
| | Google Fonts (Barlow) | Typography, loaded from the web |
| **Backend** | Python, FastAPI, Uvicorn | API, and serving the frontend |
| | Scrapy | Web crawling |
| | scikit-learn, bm25s, PyStemmer | TF-IDF, BM25 and word stemming |
| | Sentence Transformers (`BAAI/bge-small-en-v1.5`) | Embeddings |
| **Database** | MySQL with PyMySQL | Articles and crawl progress |
| | ChromaDB (embedded, stored on disk) | Passage embeddings |
| **Authentication and security** | None for users | See [Security notes](#security-notes) |
| **External services** | Ollama with `qwen3:8b` (runs locally) | Writing answers |
| | Hugging Face Hub | Downloads the embedding model on first use (and the rerankers, for their evaluation only) |
| | goal.com, soccernews.com | Article sources |
| **Development tools** | `unittest`, python-dotenv, httpx | Tests, configuration, HTTP calls to language models |

## 3. Project architecture

One FastAPI process serves both the web pages and the API. MySQL is the source of truth. The search indexes are files built from it, so they can always be rebuilt.

```mermaid
flowchart TD
    Sites["GOAL and SoccerNews"] --> Crawler["Scrapy crawler"]
    Crawler --> MySQL[("MySQL")]
    MySQL --> Indexer["Indexing scripts"]
    Indexer --> Sparse["TF-IDF and BM25 files"]
    Indexer --> Chroma[("ChromaDB")]

    Browser["Browser"] -->|HTTP| API["FastAPI app"]
    API --> Retrieval["Retrieval methods"]
    Retrieval --> Sparse
    Retrieval --> Chroma
    API -->|article details| MySQL
    API -->|question and passages| LLM["Ollama (local language model)"]
    API -->|starts in background| Crawler
    API -->|starts in background| Indexer
```

| Module in `backend/sportsfinder/` | Responsibility |
|---|---|
| `crawler/` | Downloads pages, extracts articles, saves them to MySQL, and remembers how far each source was crawled |
| `dedup.py` | Detects identical and near-identical articles |
| `indexing/` | Reads articles from MySQL, cleans and splits text, builds and updates the indexes |
| `retrieval/` | The four search methods and the recency boost, plus a reranker used only by the evaluation. All share the same `search(query, k)` interface. |
| `rag/` | Builds the prompt, calls the language model, and checks its citations |
| `api/` | API routes, the scheduled refresh (`scheduler.py`) and on-demand checks for new articles (`freshness.py`) |
| `config.py` | Project paths and database settings from `.env` |

## 4. Project structure

```text
RAG-football_new/
├── .env.example              Template for your settings
├── backend/
│   ├── requirements.txt      Python dependencies
│   ├── scrapy.cfg            Tells Scrapy where its settings are
│   ├── config/               CSS selectors for each news site (JSON)
│   ├── sportsfinder/
│   │   ├── api/              FastAPI app and background jobs
│   │   ├── crawler/          Spiders, MySQL storage, "crawlall" command
│   │   ├── indexing/         Text processing, index building and updating
│   │   ├── rag/              Prompt, citations, language model connection
│   │   ├── retrieval/        tfidf, bm25, vector, hybrid, recency, rerank
│   │   ├── config.py
│   │   └── dedup.py
│   └── tests/                Unit tests
├── frontend/
│   ├── index.html            Search and Ask
│   ├── explorer.html         Index explorer (not linked from the menu)
│   ├── evaluation.html       Evaluation results (not linked from the menu)
│   ├── handcheck.html        Manual grading of relevance labels
│   ├── css/  js/
├── evaluation/
│   ├── *.py                  Evaluation scripts
│   ├── RUBRIC.md             Grading rules
│   ├── data/
│   │   ├── queries.jsonl         40 search queries
│   │   ├── qrels.jsonl           991 relevance grades
│   │   ├── handcheck.csv         102 grades by a person
│   │   ├── rag_questions*.json*  Questions for testing Ask, and corrections
│   │   └── ...                   Pooled articles, snapshot details, labels from before duplicate removal
│   └── results/
│       ├── search/           Scores of the search methods, and the re-score
│       ├── grading/          Agreement between graders, second AI's grades
│       ├── reranker/         Reranker test
│       └── models/           Language model comparison and earlier Ask tests
├── sql/                      Database setup scripts
├── docs/                     Screenshots, crawler notes, demo script
├── data/                     Local crawl data (contents not in Git)
└── indexes/                  Built search indexes (not in Git, created by you)
```

## 5. Main features

### Search

The page shows 10 results at a time, from the 50 best matches.

| Method | How it ranks | Good for |
|---|---|---|
| TF-IDF | Cosine similarity of weighted word counts | A simple baseline |
| BM25 | Keyword score that limits repeated words and adjusts for article length (`k1=1.5`, `b=0.75`) | Exact names and terms |
| Vector | Similarity between the query and each article's best passage | Different wording, same meaning |
| Hybrid (default) | Top 100 results from BM25 and from vector search, merged with RRF | General use |

TF-IDF and BM25 share the same text processing: lowercase, remove accents and common words, then reduce words to their stem ("injuries" becomes "injuri").

The page ranks by relevance only. The API also offers a recency boost (`recency=true`), which takes the top 50 results and lowers the score of older ones. The boost halves every 30 days, but a score never drops below 30% of its original value.

### Ask

![An answer with citations](docs/screenshot-ask.png)

Writes a 2 to 5 sentence answer from up to 8 passages. While it waits, the answer box shows a loading spinner. The text appears as the model writes it, and its citations are checked at the end. Citations such as `[1]` link to the matching result, and the app removes citations that point to no source. The model states dates for anything that can change ("As of 28 June 2026, ...").

The articles the model read are listed under the answer once it cites the first of them. The model is told to refuse when the passages do not contain the answer. When it refuses, the page shows only "The articles found do not answer this question." and no articles, because none of them are relevant. Plain Search still lists every match.

### Fresh news

- **Scheduled refresh:** every 60 minutes by default, the app crawls both sites and updates the indexes.
- **On-demand check:** if the newest search result is over 6 hours old, the app reads the first listing page of each site. This takes at most 15 seconds and happens at most once every 10 minutes. New articles that match are returned in the API's `fresh` field if they are less than 48 hours old and contain all the main search words (two thirds of them for searches of three words or more). The page does not list them, and Ask does not read them until they are indexed.

### Duplicate detection

Before saving an article, the crawler rejects it if the URL or cleaned text already exists, or if an article with the same title shares at least 80% of its five-word sequences.

### Index explorer

Open `/explorer.html` (it is not linked from the search page). Type one word to see its stored form, how many articles contain it (document frequency), its rarity score (idf), and the articles where it matters most.

![Index explorer](docs/screenshot-explorer.png)

### Evaluation pages

These pages are not linked from the search page; open them by address. The Evaluation page (`/evaluation.html`) shows the saved scores of every method. The hand-check page (`/handcheck.html`) lets a person grade articles without seeing the AI's grades. The results are in [section 11](#11-evaluation-and-results).

![Evaluation page](docs/screenshot-evaluation.png)

## 6. Database design

```mermaid
erDiagram
    articles {
        bigint id PK
        varchar title
        longtext content
        datetime published_at "UTC, may be empty"
        varchar source "GOAL or SoccerNews"
        text url
        varchar normalized_url UK
        datetime crawled_at
        varchar title_key "cleaned title"
        char content_hash UK "SHA-256 of cleaned text"
    }
    crawl_state {
        varchar source PK
        datetime latest_published_at
        datetime last_successful_crawl_at
        varchar status "running, success or partial"
    }
    articles_removed_duplicates {
        bigint id PK
        varchar title "same columns as articles"
    }
    crawl_state ||..o{ articles : "tracks crawling of"
    articles ||..o{ articles_removed_duplicates : "kept copy of"
```

The dotted lines are logical links. **There are no foreign keys**, and the database does not record which article a removed duplicate matched.

| Table | Purpose |
|---|---|
| `articles` | Every collected article. New ones are added by the crawler. |
| `crawl_state` | One checkpoint per crawl type, so the next crawl knows where to resume. Names can differ from `articles.source`: live GOAL crawls use `GOAL live news`. |
| `articles_removed_duplicates` | Backup of duplicates removed by `dedup clean`. Created only when duplicates are found. |

ChromaDB holds one collection, `chunks`. Each entry stores a passage, its embedding, and the `article_id` that links it back to MySQL.

## 7. Installation and setup

### Prerequisites

- Python 3.11 or later (checked with 3.12)
- MySQL 8 or later, including the `mysql` command-line client
- Git
- [Ollama](https://ollama.com/download). Only needed for **Ask**.
- Several GB of free disk space. With about 51,000 articles, the indexes take 2 GB and the `qwen3:8b` model takes 5.2 GB.

On Windows, if `mysql` is not recognized, add MySQL's `bin` folder (for example `C:\Program Files\MySQL\MySQL Server 8.0\bin`) to your `PATH`.

**Memory and disk.** An earlier version with 50,553 articles, measured on a Mac with 16 GB of memory:

| | Memory | Disk |
|---|---|---|
| App after the first vector or hybrid search | 2.1 GB | |
| `qwen3:8b` while answering, and for 5 minutes after | 5.3 GB | 5.2 GB |
| TF-IDF, BM25 and vector indexes | | 48 MB, 72 MB and 1.9 GB |

On Windows with a GTX 1080, the same model used 6.2 GB of graphics memory with the current settings. On a computer with 8 GB of memory, use `qwen3:4b-instruct`.

### Step 1: Clone the repository

```bash
git clone https://github.com/Jer1ckk/RAG-football_new.git
cd RAG-football_new
```

### Step 2: Install dependencies

Windows (PowerShell):

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend/requirements.txt
```

macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
```

Keep this environment active for all later steps.

### Step 3: Create the database

Open a MySQL prompt **from the project root** (the `source` paths below depend on it):

```bash
mysql -u root -p
```

Then run the following, with a password of your choice:

```sql
CREATE DATABASE IF NOT EXISTS sports_ir CHARACTER SET utf8mb4;
CREATE USER 'sports_crawler'@'localhost' IDENTIFIED BY 'choose-a-password';
GRANT SELECT, INSERT, UPDATE, DELETE, CREATE ON sports_ir.* TO 'sports_crawler'@'localhost';

USE sports_ir;
source sql/001_mysql_storage.sql
source sql/003_article_dedup.sql
ALTER TABLE articles ADD UNIQUE KEY unique_content_hash (content_hash);
exit
```

Run these scripts once. Skip `002_existing_url_collation.sql` on a new database; it only fixes `articles` tables created before this setup.

<details>
<summary>Upgrading a database that already contains articles</summary>

Apply `003_article_dedup.sql`, but run these commands from `backend/` **before** the `ALTER TABLE` line. `clean` moves duplicates out of `articles`, so back up the database first.

```bash
python -m sportsfinder.dedup backfill
python -m sportsfinder.dedup clean
```

</details>

### Step 4: Configure environment variables

```powershell
Copy-Item .env.example .env    # Windows PowerShell
```

```bash
cp .env.example .env           # macOS or Linux
```

Open `.env` and set `DB_PASSWORD` to the password from step 3. See [section 8](#8-environment-variables) for the other settings.

### Step 5: Install the language model (for Ask)

Install and start Ollama, then run:

```bash
ollama pull qwen3:8b
```

On a computer with little memory, pull `qwen3:4b-instruct` instead and set `LLM_MODEL=qwen3:4b-instruct` in `.env`. Do not use plain `qwen3:4b`: it cannot turn off its thinking mode, so its reasoning appears in the answer and slows it down.

### Step 6: Collect articles

The repository contains no articles, so a new database starts empty.

> **Check permission first.** Read each site's terms before crawling. The project's crawler notes record that GOAL Singapore's terms prohibit live scraping and that SoccerNews requires written permission to copy substantial article text. If you lack permission, ask a project member about a database dump you are allowed to use.

For a small first crawl:

```bash
cd backend
python -m scrapy crawlall --live-soccernews --live-goal --max-pages 3
```

The crawler obeys `robots.txt`, waits about 2 seconds between requests, and pauses for 30 to 60 seconds after every 50 articles, so larger crawls take time.

Useful options: `--max-pages N`, `--max-articles N`, `--date-from YYYY-MM-DD`, `--date-to YYYY-MM-DD`. A completed run saves a checkpoint, and later runs only look back 2 days before it. If you want older news, choose a larger `--max-pages` on the **first** run.

### Step 7: Build the search indexes

From `backend/`:

```bash
python -m sportsfinder.indexing build --method tfidf
python -m sportsfinder.indexing build --method bm25
python -m sportsfinder.indexing build --method vector
```

The vector build downloads the embedding model the first time and is the slowest step. It uses a GPU when PyTorch finds one. If interrupted, run it again and it continues where it stopped.

### Step 8: Start the application

From `backend/`:

```bash
python -m uvicorn sportsfinder.api.app:app
```

Open <http://localhost:8000>. Startup loads all indexes and can take a minute.

> While running, the app crawls both sites automatically. To prevent this, set `REFRESH_MINUTES=0` and `TOPUP=off` in `.env` **before** starting it.

### Other useful commands

From `backend/`:

| Command | What it does |
|---|---|
| `python -m sportsfinder.indexing update` | Adds new articles to the indexes |
| `python -m sportsfinder.indexing stats` | Shows index statistics |
| `python -m sportsfinder.indexing inspect injuries` | Shows how a word is indexed |
| `python -m sportsfinder.retrieval search --method bm25 "salah injury"` | Searches from the terminal |
| `python -m sportsfinder.api.scheduler` | Runs one crawl and index update now |
| `python -m unittest discover` | Runs the tests ([section 12](#12-tests)) |

From the project root:

| Command | What it does |
|---|---|
| `python evaluation/run_eval.py` | Recalculates the scores and overwrites them in `evaluation/results/search/` |
| `python evaluation/agreement.py` | Compares the hand-check grades with Claude's |
| `python evaluation/second_judge.py` | Has the local model grade the hand-check sample and compares all three graders |
| `python evaluation/rescore.py` | Tests whether the method ranking changes with a different grader |
| `python evaluation/rerank_eval.py` | Tests rerankers on Hybrid's results with the original grades |
| `python evaluation/rerank_judge.py` | Has the local model grade the reranked results, then compares them (takes hours) |
| `python evaluation/compare_models.py prepare` | Saves the prompts for the 100 model-comparison questions |
| `python evaluation/compare_models.py run --model qwen3:8b` | Has one Ollama model answer them |
| `python evaluation/compare_models.py report` | Compares all models that have been run |
| `python evaluation/rag_eval.py --label run1` | Sends 12 test questions to the running app |

Two more scripts prepared the test data. **Do not run them on the finished data:** `pool.py` replaces the pooled articles, and `make_handcheck.py` replaces `handcheck.csv` with a new, ungraded sample.

`run_eval.py` is only meaningful with the project's original database. The relevance labels refer to article ids, and a fresh crawl assigns different ones.

### Hosting online

The local setup needs about 2 GB of memory and 2 GB of index files, more than free hosting offers. The hosted version moves the heavy parts into **TiDB Cloud**, a free MySQL-compatible database that also has vector search and BM25 full-text search. Everything below has a free plan without a credit card at the time of writing; check each service's current terms.

| Part | Service |
|---|---|
| Articles, passages, embeddings, full-text index | TiDB Cloud Starter, in a region with full-text search (for example AWS N. Virginia; put the Render service in the same region) |
| Website and API | Render free web service (`render.yaml`), about 230 MB of memory |
| Hourly crawl and embedding of new passages | GitHub Actions (`.github/workflows/crawl.yml`) |
| Answers | Groq, with `qwen/qwen3.8-27b` |

What changes on the hosted site:

- **BM25** is TiDB's full-text search over passages (each article scores as its best passage), not the article-level index built by `bm25.py`. **Vector** uses the same bge-small embeddings, computed with fastembed (ONNX) instead of PyTorch; the vectors are identical. **Hybrid** is the same RRF fusion.
- **TF-IDF** and the **Index explorer** need the local index files, so the hosted site hides them. The evaluation results were made with the local indexes.
- Render's free service sleeps after 15 minutes without visitors; the next visit takes about a minute.
- Groq's free plan allows about 45 answers a day with this model, so public mode limits Ask (see [Environment variables](#8-environment-variables)).

**Steps**

1. **TiDB:** create a free Starter cluster, then a database `sports_ir`. Run `sql/001_mysql_storage.sql`, the `ALTER TABLE` part of `sql/003_article_dedup.sql`, and `sql/004_tidb_search.sql` in its SQL editor.
2. **Copy your data** (once, from the computer that has it): add the `TIDB_*` values to `.env` (see `.env.example`), keep the local `DB_*` values, and run

   ```powershell
   python deploy/migrate_to_tidb.py
   ```

   It copies the articles and every passage with its embedding, so nothing is embedded again. It can be rerun safely.
3. **GitHub Actions:** in the repository's **Settings → Secrets and variables → Actions → Secrets**, add five **repository secrets**, one at a time (**New repository secret**; the name in one box, only the value in the other, no `=` or quotes):

   | Name | Value |
   |---|---|
   | `DB_HOST` | the `TIDB_HOST` value |
   | `DB_NAME` | `sports_ir` |
   | `DB_USER` | the `TIDB_USER` value |
   | `DB_PASSWORD` | the `TIDB_PASSWORD` value |
   | `SPORTSFINDER_CONTACT_EMAIL` | your contact email |

   Then open **Actions → Crawl and sync → Run workflow** once to check it. An error such as `Set DB_NAME, DB_USER in .env or the environment` means those secrets are missing or misnamed.
4. **Render:** sign in with GitHub, choose **New → Blueprint** and select this repository. Enter `DB_HOST`, `DB_USER`, `DB_PASSWORD` (TiDB) and `LLM_API_KEY` (Groq) when asked.

To try the hosted mode locally, install `backend/requirements-web.txt` and set `SEARCH_BACKEND=tidb`, `DB_SSL=on` and the TiDB values in `.env`.

**Running it**

- **Who does what:** every hour GitHub Actions crawls new articles into TiDB, splits them into passages and embeds them (`tidb-sync`). Render only embeds the visitor's question. This keeps running while Render sleeps and while your own computer is off.
- **Local and hosted data are separate:** the hourly crawl updates TiDB only. The local MySQL database and `indexes/` (including ChromaDB) change only when you crawl and index on your own computer.
- **Sleeping:** to keep the site awake, have a free uptime monitor such as UptimeRobot request `https://<your-site>.onrender.com/api/index/stats` every 5 minutes. Render's free plan gives 750 hours a month, enough for one service awake all the time, but not two.
- **Scheduled runs stop after 60 days without commits:** GitHub disables scheduled workflows in inactive repositories and emails you first. Re-enable it under **Actions → Crawl and sync**, or push any commit.
- **Free limits:** TiDB Starter allows 5 GB of storage and 50 million Request Units a month (the full dataset uses about 0.4 GB). Past the Request Unit limit the database is slowed until the next month, not billed. Groq's limits are covered above.
- **Dropped connections:** hosted databases sometimes close connections; the crawler reconnects once and retries.
- **Changing the TiDB password:** update it in three places: `.env`, the GitHub secret `DB_PASSWORD` and the Render variable `DB_PASSWORD`.

## 8. Environment variables

Settings live in `.env` in the project root. Git ignores this file; never commit it.

```dotenv
# Contact address sent to websites in the crawler's User-Agent
SPORTSFINDER_CONTACT_EMAIL=contact@example.invalid

# MySQL connection
DB_HOST=localhost
DB_PORT=3306
DB_NAME=sports_ir
DB_USER=sports_crawler
DB_PASSWORD=

# Language model (runs locally through Ollama)
LLM_MODEL=qwen3:8b
OLLAMA_URL=http://localhost:11434

# Background updates
REFRESH_MINUTES=60
TOPUP=on
```

| Variable | Required | Description |
|---|---|---|
| `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER` | Yes | MySQL connection |
| `DB_PASSWORD` | Yes | Must be present, even if empty |
| `SPORTSFINDER_CONTACT_EMAIL` | For crawling | Use an address you read. See the note below. |
| `LLM_MODEL` | No | Ollama model name. Default `qwen3:8b`. Pull the model before using it. |
| `OLLAMA_URL` | No | Default `http://localhost:11434` |
| `REFRESH_MINUTES` | No | Minutes between automatic crawls. `0` turns them off. |
| `TOPUP` | No | `off` disables the on-demand check during searches |
| `SEARCH_BACKEND` | No | `tidb` serves search from TiDB Cloud instead of the local index files. See [Hosting online](#hosting-online). |
| `DB_SSL` | No | `on` encrypts the database connection. Required by TiDB Cloud. |
| `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_API_KEY` | No | `LLM_PROVIDER=openai` uses a hosted API such as Groq instead of Ollama |
| `LLM_REASONING_EFFORT` | No | Sent to the hosted API. `none` turns off Qwen3's thinking on Groq. |
| `PUBLIC_MODE` | No | `on` blocks hand-check edits and limits Ask (below) |
| `ASK_PER_MINUTE`, `ASK_PER_DAY` | No | Public mode: answers per visitor. Defaults 2 and 10. |
| `ASK_DAILY_LIMIT` | No | Public mode: answers for the whole site per day. `0` (default) means no limit. |
| `ASK_CACHE_MINUTES` | No | Public mode: a repeated question reuses its answer for this long. Default 180. |
| `ASK_PASSAGES` | No | Passages given to the language model per answer. Default 8. |

Variables set in your terminal override `.env`.

**Contact email note:** crawls started by the app use the value in `.env`. When you run `scrapy` yourself, set the variable in the terminal too, because Scrapy reads its settings before `.env` is loaded:

```powershell
$env:SPORTSFINDER_CONTACT_EMAIL = "you@example.com"    # PowerShell
```

```bash
export SPORTSFINDER_CONTACT_EMAIL="you@example.com"    # macOS or Linux
```

## 9. API documentation

Base URL: `http://localhost:8000`. No authentication is required. FastAPI also provides interactive documentation at <http://localhost:8000/docs>.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/search` | Search articles |
| POST | `/api/ask` | Answer a question with citations |
| POST | `/api/ask/stream` | The same answer, sent piece by piece as it is written (the search page uses this) |
| GET | `/api/index/term/{word}` | Show how a word is indexed (`limit` 1 to 100, default 10) |
| GET | `/api/index/stats` | Index statistics and background job status |
| GET | `/api/eval/results` | Saved evaluation scores |
| GET | `/api/handcheck` | Articles to grade by hand |
| PUT | `/api/handcheck/{index}` | Save a grade: `{"grade": 0}`, `1`, `2`, or `null` to clear |
| GET | `/api/handcheck/agreement` | Compare your grades with the AI's. Returns 409 until all are graded. |

### `GET /api/search`

| Parameter | Default | Description |
|---|---|---|
| `q` | required | Query, 1 to 300 characters |
| `method` | `hybrid` | `tfidf`, `bm25`, `vector` or `hybrid` |
| `k` | `10` | Number of results, 1 to 50 |
| `recency` | `false` | Boost recent articles |

```text
GET /api/search?q=salah+injury&method=hybrid&k=1
```

Example response (values are illustrative):

```json
{
  "query": "salah injury",
  "method": "hybrid",
  "recency": false,
  "took_ms": 120.3,
  "results": [
    {
      "rank": 1,
      "article_id": 123,
      "score": 0.0328,
      "title": "Example article title",
      "source": "GOAL",
      "published_at": "2026-12-11T06:45:04",
      "url": "https://www.goal.com/en-sg/news/example",
      "snippet": "The first 45 words of the article …"
    }
  ],
  "fresh": [],
  "freshness": null
}
```

`fresh` lists matching articles that are not indexed yet. `freshness` is `null` when `TOPUP=off`.

### `POST /api/ask`

```json
{ "q": "Is Mohamed Salah injured?", "method": "hybrid", "recency": false }
```

Only `q` is required. The response has the same `results`, `fresh` and `freshness` fields as search, plus (illustrative values):

```json
{
  "answer": "As of 28 June 2026, the player has a hamstring strain [8].",
  "answered": true,
  "cited": [8],
  "sources": [1, 2, 3, 4, 5, 6, 7, 8],
  "model": "ollama/qwen3:8b",
  "error": null,
  "stale_note": "The newest article this answer uses is from 28 June 2026 (5 months ago). It may be out of date.",
  "ranking": "relevance + recency (RRF)",
  "took_ms": 12000.0,
  "search_ms": 150.0
}
```

The numbers in `cited` and `sources` are result ranks. `answered` is `false` when the answer cites no article, which is the case when the model refuses; the page then shows no articles. `stale_note` warns when the newest cited article is more than 7 days old; the page does not display it. If the language model is unavailable, the status is still 200, `answer` is `null`, and `error` gives the reason.

### `POST /api/ask/stream`

Takes the same body and returns one JSON object per line (`application/x-ndjson`), each with a `type`:

| `type` | Contents |
|---|---|
| `results` | The articles and search details, sent before the model starts writing |
| `token` | The next piece of text, in `text`. Its citations are not checked yet |
| `done` | The finished `answer` with checked citations, plus `answered`, `cited`, `model`, `error`, `stale_note` and `took_ms` |
| `fresh` | The `fresh` and `freshness` fields, sent last because checking the sites can take several seconds |

**Common errors:** 400 for an unknown method or a word that cannot be looked up, 404 for missing evaluation files, 422 for invalid parameters.

### Security notes

- There are no user accounts. Without `PUBLIC_MODE=on`, there is no rate limiting and anyone who can reach the server can change hand-check grades, so only expose the app to the internet in public mode.
- Public mode blocks hand-check edits (403) and limits Ask per visitor and per day (429). The limits are kept in memory and reset when the server restarts. A visitor is recognized by IP address, which a determined user can change; the site-wide daily limit still protects the language model quota.
- Secrets are read from `.env` or the host's environment settings, and database queries use bound parameters for user-supplied values.
- With a local Ollama, questions and article passages stay on your computer. With a hosted API (`LLM_PROVIDER=openai`), they are sent to that provider.

## 10. How the application works

### Collecting and indexing articles

1. The crawler reads `robots.txt`, then opens each site's news listing.
2. It skips articles already stored or outside the date window, and opens the rest.
3. Each article's title, text and date are extracted with the CSS selectors in `backend/config/`.
4. New, non-duplicate articles are saved to MySQL.
5. The crawl stops after two listing pages in a row add nothing new, when a limit is reached, or when there are no more pages.
6. The index update embeds only the new articles, and rebuilds TF-IDF and BM25 completely because their scores depend on the whole collection.
7. The running app notices the changed index files and reloads them in the background.

### Searching

1. The browser calls `/api/search` for the top 50 and shows them 10 per page.
2. The chosen method returns the best article ids, adjusted for recency if requested.
3. The app loads those articles from MySQL.
4. If the first 10 results are all old, it may run the on-demand check.
5. The browser shows the ranked list.

### Asking a question

```mermaid
sequenceDiagram
    participant B as Browser
    participant A as FastAPI
    participant R as Retrieval
    participant D as MySQL
    participant L as Language model
    B->>A: POST /api/ask/stream
    A->>R: Search by relevance and by relevance with recency
    R-->>A: Two ranked lists
    A->>D: Load article details
    A->>A: Merge lists, drop repeated titles, keep top 8
    A-->>B: The articles
    A->>R: Get best passage of each article
    A->>L: Question, dated passages and rules
    L-->>A: Answer with citations, piece by piece
    A-->>B: Each piece as it arrives
    A->>A: Remove invalid citations, check article age
    A-->>B: Checked answer, then newly published articles
```

Each of the two lists holds 15 articles. If the request sets `recency: true`, only the recency-boosted list is used.

## 11. Evaluation and results

### How the search methods were tested

1. **Queries:** 40 queries of five types, each with a written description of what the user needs.
2. **Pooling:** the top 10 articles of all four methods were collected for each query, giving 991 query-article pairs.
3. **Grading:** an AI model (Claude) graded each pair 0 (not relevant), 1 (partly) or 2 (highly relevant), following `evaluation/RUBRIC.md`.
4. **Scoring:** every method was scored with the same grades, on a fixed snapshot of the collection so that new articles cannot change the result.

| Metric | What it measures |
|---|---|
| P@10 | Share of the top 10 that is relevant |
| MAP | How early the relevant articles appear, over the whole list |
| MRR | How high the first relevant article is |
| nDCG@10 | Quality of the top 10 order, with more credit for highly relevant articles near the top. This is the main metric. |

### Search results

| Method | P@10 | MAP | MRR | nDCG@10 |
|---|---|---|---|---|
| TF-IDF | 0.590 | 0.314 | 0.765 | 0.533 |
| BM25 | 0.705 | 0.423 | 0.918 | 0.683 |
| Vector | 0.690 | 0.422 | 0.916 | 0.649 |
| **Hybrid** | **0.750** | **0.462** | **0.919** | **0.736** |

Higher is better for every column. Because an AI wrote the grades, use these scores to compare methods rather than as absolute quality. These and the results below are saved in `evaluation/results/`.

**nDCG@10 by query type**

| Type (queries) | Example | TF-IDF | BM25 | Vector | Hybrid |
|---|---|---|---|---|---|
| Entity (10) | Mohamed Salah injury | 0.470 | 0.631 | 0.657 | **0.743** |
| Event (10) | Champions League final | 0.431 | 0.647 | 0.730 | **0.736** |
| Topical (10) | manager sacked after poor run of results | 0.648 | **0.781** | 0.568 | 0.766 |
| Semantic (5) | coach lost his job | 0.497 | 0.573 | 0.578 | **0.599** |
| Time (5) | January transfer window deals | 0.671 | 0.779 | 0.707 | **0.801** |

Vector is stronger on entity and event queries and BM25 on topical and time queries, which is why combining them works. With only five semantic and five time queries, small differences there are not reliable.

**Variants.** Without stemming, nDCG@10 falls from 0.683 to 0.569 for BM25 and from 0.533 to 0.447 for TF-IDF. With the recency boost it is 0.355 for BM25 and 0.532 for Hybrid. All four variants return many articles that nobody graded (25% to 48% of their top 10), and those count as not relevant, so their true scores may be higher.

### How reliable are the grades?

One person graded a random sample of 102 pairs on the hand-check page (`/handcheck.html`) without seeing Claude's grades. A second AI model (Qwen3 8B) graded the same pairs. Kappa is agreement corrected for chance.

| Graders | Same grade (0/1/2) | Kappa | Same on relevant or not | Kappa |
|---|---|---|---|---|
| Person and Claude | 58.8% | 0.38 | 77.5% | 0.48 |
| Person and Qwen | 58.8% | 0.38 | 78.4% | 0.46 |
| Claude and Qwen | 67.6% | 0.49 | 81.4% | 0.49 |

Agreement is only fair to moderate, so small score differences mean little. The main result still holds: Hybrid has the highest nDCG@10 when either grader's 102 grades replace Claude's. When each grader's pattern of disagreement is applied to all 991 labels at random (1,000 trials), Hybrid comes first in 87% of trials for the person and 94% for Qwen. These figures come from `evaluation/rescore.py`; its Vector and Hybrid scores differ from the table above by up to 0.02 because the vector index has been updated since.

### Would a reranker help?

A cross-encoder (`ms-marco-MiniLM-L6-v2`) re-ordered Hybrid's top results. Reranking brings up articles that had never been graded, so Qwen3 8B graded all 679 query-article pairs in the three top-10 lists without seeing which method found them. These scores use Qwen's grades and cannot be compared with the first table.

| Order | nDCG@10 | Difference from Hybrid (95% interval) | Extra time per search |
|---|---|---|---|
| Hybrid | 0.837 | | |
| Hybrid, top 20 reranked | 0.830 | -0.007 (-0.031 to +0.017) | 94 ms |
| Hybrid, top 50 reranked | 0.835 | -0.002 (-0.032 to +0.029) | 167 ms |

The test found no measurable gain, so the app does not use a reranker. A larger one (`bge-reranker-base`) scored lower on the original grades and added 0.7 to 1.8 seconds. The code is in `retrieval/rerank.py` and is used only by the evaluation.

### Which language model writes the best answers?

Three local models answered the same 100 questions (80 answerable, 20 not) from exactly the same retrieved articles, on a GTX 1080 (8 GB).

| | `qwen3:8b` (used) | `qwen3:4b-instruct` | `gemma3:4b` |
|---|---|---|---|
| Correct, when the articles contain the fact | **59/62** | 57/62 | 58/62 |
| Refused the unanswerable questions | **20/20** | 18/20 | 16/20 |
| Gave an answer when the articles lack the fact | 4/8 | **1/8** | 7/8 |
| Sentences without a citation | 11/146 (8%) | 50/235 (21%) | **14/267 (5%)** |
| Median time per answer | 6.6 s | 4.9 s | **4.7 s** |
| GPU memory | 6.2 GB | 3.9 GB | **3.0 GB** |

All three are about equally correct; the differences of one or two answers are too small to mean anything. `qwen3:8b` is used because it was the only one to refuse every unanswerable question. Its costs are about 2 seconds more per answer and 2 to 3 GB more GPU memory. `qwen3:4b-instruct` is the better choice for a smaller computer: it was the most careful when the fact was missing, but it cites less consistently.

Limits of this test: answers were graded by a pattern match, and only the ones it marked wrong were then read. Corrections are listed in `evaluation/data/rag_questions_review.json`. The test checks that a citation is present, not that the cited article supports the sentence.

## 12. Tests

The suite has 113 tests in 22 files. They cover crawling, duplicate detection, text processing, each search method, the metrics, the API, answers and citations, streaming, and the background updates. From `backend/`:

```bash
python -m unittest discover            # all tests
python -m unittest tests.test_rag      # one file
```

The tests use small fake data, so they need neither the article database nor Ollama.

The MySQL integration test is skipped by default. It writes to the database, so only enable it (`SPORTSFINDER_TEST_MYSQL=1`) with the `DB_*` settings pointing at an empty, disposable one.

## 13. Design decisions

| Decision | Reason | Cost |
|---|---|---|
| Hybrid is the default search | Best score on every overall metric | Slower than BM25: 93 ms against 0.3 ms per query in the evaluation |
| RRF to merge the lists | BM25 and vector scores are on different scales, and RRF needs only the positions | Ignores how large a score difference is |
| 250-word passages with a 50-word overlap | One embedding cannot represent a long article well, and the overlap keeps sentences at the edges together with their context | More embeddings to store |
| 8 articles for each answer | Enough to compare several reports, and the prompt fits the model's context (about 3,700 tokens at most in the 100-question test) | Facts in lower-ranked articles are missed |
| Ask also ranks by recency | Football news goes out of date quickly | An older, more relevant article can be pushed down |
| Local model through Ollama | Free to run, and questions stay on your computer | Needs a good GPU, and is weaker than large online models |
| `qwen3:8b` | Best at refusing questions it cannot answer | About 2 seconds slower per answer and 2 to 3 GB more GPU memory than the 4B models |
| No reranker | No measurable gain in the test | A reranker trained on football news might do better |
| No articles shown when Ask refuses | Articles that do not answer the question look relevant if they stay on screen | To see them, the user has to run a plain search |

## 14. Known limitations

- **A citation does not prove a sentence.** The app removes citations to articles that do not exist, but does not check that the cited article supports the claim. In a live test, the model named the right World Cup winner but cited an article written before the tournament.
- **Answers can be wrong.** In another live test, the model said a ban had been reduced although one of its articles reported that it had been upheld. Open the cited articles before relying on an answer.
- **Search can miss the source.** In the 100-question test, the article that held the answer was among the 8 retrieved for 50 of 70 questions. Another article often held the same fact.
- **Ask is slow.** New questions took about 11 to 24 seconds in the running app on a GTX 1080, including the search. The first question also loads the model.
- **Vector results can shift slightly.** The vector index uses approximate search, so adding articles can change the lower results even for the fixed snapshot. Hybrid's nDCG@10 moved from 0.745 to 0.736 after 961 articles were added, and is 0.731 with the current index.
- **The grades are mostly from an AI.** Only 102 of the 991 were also graded by a person, and by one person only.
- **Results cannot be reproduced from the repository alone.** It contains no articles, and the grades refer to ids in the original database.
- **Two English-language sources.** Anything GOAL and SoccerNews do not cover cannot be found.

## 15. Troubleshooting

| Problem | Solution |
|---|---|
| `Set DB_... in .env or the environment` | Create `.env` in the project root, not in `backend/`, and fill in the named values. |
| `MySQL connection failed` | Check that MySQL is running and that the `DB_*` values are correct. |
| `Could not initialize MySQL storage` | Apply `001_mysql_storage.sql` and `003_article_dedup.sql`, and check the user's permissions. |
| `No module named sportsfinder`, or `crawlall` is an unknown command | Activate the virtual environment and run the command from `backend/`. |
| App fails at startup because `manifest.json` is missing | Build the TF-IDF and BM25 indexes (step 7). |
| Vector search returns nothing | Build the vector index. |
| `crawlall` cannot read a snapshot | Without the `--live-...` options it reads saved HTML from `data/raw/snapshots/`, which is not in Git. |
| `No ... article links matched`, or HTTP 401, 403 or 429 | The site changed its layout or refused access. Do not try to bypass a refusal. For layout changes, update the selectors in `backend/config/`. |
| `Another crawl is running` | Wait for the other crawl. The running app may have started it. |
| "The language model is unavailable" | Start Ollama and pull the model named in `LLM_MODEL`. |
| Ask is slow or times out | The limit is 120 seconds per model call. The first question also loads the model. Try `qwen3:4b-instruct`. |
| Automatic updates seem to fail | Read `indexes/refresh.log`. |
| Port 8000 is in use | Add `--port 8001` to the `uvicorn` command. |
| The page looks unchanged after an update | Restart the app, then press Ctrl+Shift+R once. The app tells the browser to check for newer page files on every load, but a copy saved before that change is still used until a hard reload. |

## 16. Future improvements

These are suggestions. **None of them is implemented.**

- Check that each cited article supports its sentence, and mark sentences that have no citation.
- Have a third person settle the 42 pairs where the person and Claude disagree.
- Add Docker Compose for MySQL and the app, to shorten setup.
- Provide a small sample dataset that can legally be shared, so newcomers can try the app without crawling.
- Add login and rate limiting before any public deployment.
- Run the tests automatically on each pull request.
- Load `.env` in the Scrapy settings, so the contact email also applies to manual crawls.
- Support more news sources.
