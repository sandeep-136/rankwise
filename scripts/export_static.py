"""Export the index and the benchmark for the browser demo.

The page at portfolio-3d-pyzb.onrender.com/searchlab/ runs the same four
rankers in plain JavaScript. This script writes the numbers they need:
the passages, the vocabulary, idf, per-passage term counts, the LSA basis,
and the labels, plus the Python benchmark so the page can show both.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from app import evaluate, retrieval

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/searchlab/static-data.json"

docs = json.load(open(os.path.join(HERE, "app", "data", "docs.json"), encoding="utf-8"))
idx = retrieval.Index(docs)
queries = evaluate.load_queries()
bench = evaluate.evaluate(idx, queries)

doc_terms = []
for row in idx.tf:
    pairs = [[int(j), int(c)] for j, c in enumerate(row) if c > 0]
    doc_terms.append(pairs)

docs_k, basis, k = idx.lsa()
data = {
    "docs": docs,
    "vocab": idx.vocab and [t for t, _ in sorted(idx.vocab.items(), key=lambda kv: kv[1])],
    "idf": [round(float(x), 6) for x in idx.idf],
    "doc_terms": doc_terms,
    "doc_len": [int(x) for x in idx.doc_len],
    "avg_len": round(idx.avg_len, 6),
    "lsa": {"k": k,
            "basis": [[round(float(x), 6) for x in row] for row in basis],
            "docs": [[round(float(x), 6) for x in row] for row in docs_k]},
    "queries": [{"q": q["q"], "rel": {str(d): g for d, g in q["rel"].items()}} for q in queries],
    "python_benchmark": {m: {k2: bench[m][k2] for k2 in ("ndcg", "mrr", "recall")}
                         for m in evaluate.METHODS},
    "python_wins": evaluate.best_per_query(bench),
    "stopwords": sorted(retrieval.STOPWORDS),
}
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(data, fh, separators=(",", ":"), ensure_ascii=False)
print("wrote", OUT, round(os.path.getsize(OUT) / 1024), "KB")
print(json.dumps(data["python_benchmark"], indent=1))
