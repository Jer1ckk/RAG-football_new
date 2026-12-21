# Demo script (about 8 minutes)

A live walkthrough for the presentation. Each step lists what to click, what to say, and what the audience should see. Screenshots of each step make good backup slides in case the live demo fails.

## Before the talk

1. Start the app from `backend/`: `uvicorn sportsfinder.api.app:app`. Wait for "Application startup complete" (about 10 s).
2. Warm up the language model so the first answer is not slow: open http://localhost:8000, type `Is Salah injured?` and press **Ask** once.
3. Open three tabs: http://localhost:8000 (Search), http://localhost:8000/explorer.html (Index explorer) and http://localhost:8000/evaluation.html (Evaluation). The last two are not linked from the search page, so type their addresses.
4. Backup: if Ollama is not running, Ask still shows results and explains the model is unavailable. Say so and move on.

## 1. The problem and the data (1 min, slides)

- 50,553 football articles from GOAL and SoccerNews, crawled with Scrapy into MySQL.
- 1,830 near-duplicates (3.6%) removed with 5-word shingles and Jaccard ≥ 0.8; the crawler now refuses new ones.
- Goal: compare classic and neural retrieval, then answer questions from the best results.

## 2. Inside the inverted index (1.5 min, Index explorer tab)

1. Type `injuries` and press **Look up**.
   - Say: "The word is processed exactly like the articles. 'injuries' is stored as the stem `injuri`, which also matches 'injury'."
   - Point at df (about 11,700 articles) and idf (about 2.5).
2. Type `Mbappé`.
   - Say: "Accents are removed, so 'Mbappé' and 'Mbappe' are the same term. It is rarer, so its idf is higher (about 3.9) and it counts for more in a match."
3. Point at the posting list: short articles that repeat the term get the highest TF-IDF weight, because each document vector is normalized.
4. Scroll to the most common terms: they have low idf and say little about any one article.

## 3. Four ranking methods side by side (2 min, Search tab)

1. Search `keeper blunder` with **BM25**. Say: "BM25 matches the words: articles must contain 'keeper' or 'blunder'."
2. Switch to **Vector**. Say: "Vector search matches meaning: it also finds goalkeeping 'errors', 'mistakes' and a 'misunderstanding', words the query never used."
3. Switch to **TF-IDF**, then **Hybrid**. Say: "Hybrid fuses the BM25 and vector rankings with Reciprocal Rank Fusion: an article ranked well by both rises to the top."
4. Search `coach lost his job` with **BM25**, then **Vector**.
   - BM25 returns any article heavy in "coach" and "job" (Italy job, coaching job), mostly off target.
   - Vector finds coaches who quit or left, phrased differently from the query. But its #1 result is about a coach who lost his *hands*: embeddings can be fooled by surface similarity. A good, honest example of the trade-off, and why hybrid helps.
5. Say: "Search ranks by relevance only. Recency comes in when you ask a question: football news goes out of date fast, so Ask blends the most relevant articles with the newest ones."

## 4. Evaluation (1.5 min, Evaluation tab)

- 40 queries in 5 types; the top 10 of every method pooled; 991 graded judgments.
- Read the headline: Hybrid nDCG@10 0.736 > BM25 0.683 > Vector 0.649 > TF-IDF 0.533.
- Point at the by-type table: vector is best on event queries, BM25 on topical ones. That is why combining them works.
- Point at the grey rows: without stemming both keyword methods drop; recency rows are lower bounds because many recent articles were never graded.
- Be honest about the labels: written by an LLM from a fixed rubric. A person graded 102 of them blind and agreed on relevant or not for 77.5% (kappa 0.48, moderate). All four methods are judged with the same labels, so the comparison is fair, but the absolute scores carry the LLM's biases.

## 5. Ask a question (1.5 min, Search tab)

1. Type `Why was the Manchester United manager sacked?` and press **Ask**. A spinner shows while it loads (10–20 s); explain RAG meanwhile.
   - Say: "It retrieves with hybrid search, gives the model the 8 best passages with their dates, and the model may only use those."
2. Point out the "As of …" dates in the answer, then click a citation number: it jumps to the cited article in the list below.
3. Ask `What is the capital of France?`. It refuses: "The articles found do not answer this question." No articles are listed, because none of them are relevant. The model is not allowed to use its own knowledge.
4. Mention the RAG test: 8 of 10 answerable questions answered, 2 of 2 unanswerable ones refused (`evaluation/results/models/rag_improved.jsonl`).

## 6. Staying fresh (1 min)

- Every hour the app crawls both sites and adds new articles to the indexes without a restart (show the footer: "New articles last fetched … ago").
- Search something old, such as `Ballon d'Or 2025`. The status line says the results were older than 6 hours, so the sites were checked just now. If it finds new articles, an index update starts in the background, and they show up in search results once it finishes.
- The evaluation stays fair: it always uses the frozen snapshot of 51,421 ids.

## Questions you may get

- **Why does hybrid beat vector on semantic queries?** Only 5 semantic queries; differences that small are not reliable. Say so.
- **Why not just use an LLM for search?** Retrieval is fast (BM25 0.3 ms per query), explainable through the index, and keeps answers grounded in real articles.
- **How do you know the labels are right?** I don't fully: they follow a written rubric (`evaluation/RUBRIC.md`) and the pool comes from all four methods, and I graded a blind sample of 102 myself. Agreement was moderate (kappa 0.48 on relevant or not). Hybrid still came first when my grades replaced the LLM's.
