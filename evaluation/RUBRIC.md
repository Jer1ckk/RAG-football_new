# Relevance Rubric

Each (query, article) pair in the pool gets one grade. Judge against the query's `need` field in
`data/queries.jsonl`, using the article's title and body. Do not consider which system retrieved it or its rank.

| Grade | Meaning | Test |
|---|---|---|
| **2: highly relevant** | The article is mainly about the information need. | A reader with this question would be satisfied by this article. |
| **1: partially relevant** | The need is addressed, but only in part or as a side topic. | The article contains a useful paragraph or fact, but its focus is elsewhere. |
| **0: not relevant** | The article does not address the need. | Only shares words with the query (e.g. same player, different topic), or is off-topic. |

## Rules

- **Entity queries:** the named person or club must be the subject *and* the stated aspect (injury, transfer, ...) must match. Salah scoring a goal is 0 for "Salah injury".
- **Event queries:** a passing mention of the event is 1 at most; the article must cover the event for a 2.
- **Topical and semantic queries:** any instance of the described situation counts, whatever the club or player.
- **Time queries:** the article must be about the stated period (e.g. a January window), not merely published then.
- **Duplicates:** an article that repeats another (same story, different URL) is graded on its own merits; duplicates get the same grade.
- **Betting tips, match previews with odds, and video pages** follow the same rules; they are often 0 or 1 because their focus is elsewhere.
- When torn between two grades, choose the lower one.

## Who judged

Labels are produced by an LLM (Claude) applying this rubric to the pooled results (top 10 from
TF-IDF, BM25, vector and hybrid for each query). One person graded a random sample of 102 judgments
(seed 2026, `data/handcheck.csv`) without seeing Claude's grade. They gave the same grade on 58.8% of pairs
(Cohen's kappa 0.38, fair) and agreed on relevant versus not relevant for 77.5% (kappa 0.48, moderate).
The person saw the first 80 words of each article; the pooled text given to Claude ran to 180 words.
