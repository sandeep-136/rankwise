# Rankwise

Four retrieval methods over the same 200 passages, written from scratch, with the metrics that show where each one wins and where it does not.

Live demo: https://portfolio-3d-pyzb.onrender.com/rankwise/ (static, runs in the browser, nothing to wake up)

## What it does

- **Search** 200 passages with TF-IDF cosine, BM25, LSA (truncated SVD) or a hybrid of BM25 and LSA by reciprocal rank fusion.
- **Compare rankers**: every result shows the passage id, the score, the query terms it matched, and the passage text with those terms marked. Passage ids are stable, so the same id can be followed across methods.
- **Benchmark** on 20 queries with hand-judged relevance: nDCG@10, MRR@10 and recall@10 per method, plus how many queries each ranker is best on.

## How each ranker works

| method | what it does |
| --- | --- |
| TF-IDF | sublinear term frequency, smoothed idf, cosine between the L2-normalised query and passage vectors |
| BM25 | Robertson/Sparck Jones idf with `k1=1.5`, `b=0.75`, so long passages and repeated terms stop dominating |
| LSA | truncated SVD (60 latent dimensions) of the TF-IDF matrix, then cosine in the reduced space |
| Hybrid | reciprocal rank fusion of the BM25 and LSA rankings (`k=60`), so it can only reorder what those two found |

Tokenisation is lowercase word matching with a stopword list: no stemming, no phrases, no embeddings, no model downloads. NumPy is the only dependency.

## Numbers

Corpus: 200 passages of about 340 characters each from a public-domain novel. Queries: 20, written against this corpus, with relevance judged by reading the passages (grade 2 = the passage answers the query, 1 = same scene or topic).

| ranker | nDCG@10 | MRR@10 | recall@10 | best on |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 0.478 | 0.581 | 0.567 | 11 / 20 |
| BM25 | **0.487** | 0.579 | 0.567 | 12 / 20 |
| LSA | 0.434 | 0.534 | 0.533 | 7 / 20 |
| Hybrid | **0.480** | 0.550 | **0.600** | 9 / 20 |

The hybrid has the best nDCG@10 and recall, BM25 the best MRR, and LSA is the weakest of the four here. Every method is below 0.5 nDCG@10: these passages are mostly dialogue, so a query describing a scene often shares few words with the passage that reports it. That gap is the interesting part, and it is the reason a real system would add stemming, phrase matching and a learned reranker.

## The browser demo

The live demo is a static copy of this page that runs the same four rankers in
plain JavaScript over the same passages, queries and labels. It downloads a
1.3 MB index (the LSA basis is the bulk of it), computes the benchmark in the
browser, and compares its own numbers with the Python run shipped in the same
file. Both sides use a stable sort so ties rank the same way; with the basis
rounded to six decimals the two agree on every metric.

## What this does not claim

- It is not a benchmark of BM25 or LSA in general. The corpus is one novel, and the labels were written by the same person who wrote the rankers, so this is a development guard, not independent validation.
- The "best on" column counts ties for both methods, so the numbers add up to more than 20.
- No semantic embeddings. LSA is a bag-of-words projection, and it blurs passages about similar topics as readily as it matches paraphrases.
- The index is built once at startup (0.02 s) and lives in memory. Nothing is persisted.

## Run it

```bash
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --port 8000     # http://localhost:8000
python -m pytest tests/ -q                     # 16 tests
```

## Files

```
app/retrieval.py    tokeniser, TF-IDF, BM25, LSA, RRF, search
app/evaluate.py     nDCG@10, MRR@10, recall@10 and the benchmark
app/main.py         FastAPI app and JSON endpoints
app/static/         the page (vanilla JS, no build step)
app/data/docs.json  200 passages
app/data/queries.json  20 queries with graded relevance
tests/test_rankwise.py  16 tests
```

A project by Sandeep Sagar.
