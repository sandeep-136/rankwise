"""Ranking metrics and the benchmark over the labelled queries."""

import json
import math
import os

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")

METHODS = ("tfidf", "bm25", "lsa", "hybrid")


def load_queries(path: str | None = None) -> list[dict]:
    with open(path or os.path.join(DATA, "queries.json"), encoding="utf-8") as fh:
        doc = json.load(fh)
    out = []
    for row in doc["queries"]:
        out.append({"q": row["q"], "rel": {int(k): int(v) for k, v in row["rel"].items()}})
    return out


def dcg(gains: list[int]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked: list[int], rel: dict[int, int], k: int = 10) -> float:
    gains = [rel.get(d, 0) for d in ranked[:k]]
    ideal = sorted(rel.values(), reverse=True)[:k]
    best = dcg(ideal)
    return dcg(gains) / best if best else 0.0


def reciprocal_rank(ranked: list[int], rel: dict[int, int], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if rel.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def recall_at_k(ranked: list[int], rel: dict[int, int], k: int = 10) -> float:
    wanted = {d for d, g in rel.items() if g > 0}
    if not wanted:
        return 0.0
    return len(wanted & set(ranked[:k])) / len(wanted)


def evaluate(index, queries: list[dict], k: int = 10) -> dict:
    out = {}
    for method in METHODS:
        per = []
        for row in queries:
            hits = index.search(row["q"], method=method, top=k)
            ranked = [h["doc"] for h in hits]
            per.append({
                "q": row["q"],
                "ndcg": round(ndcg_at_k(ranked, row["rel"], k), 3),
                "rr": round(reciprocal_rank(ranked, row["rel"], k), 3),
                "recall": round(recall_at_k(ranked, row["rel"], k), 3),
                "top": ranked[:5],
            })
        out[method] = {
            "ndcg": round(sum(p["ndcg"] for p in per) / len(per), 3),
            "mrr": round(sum(p["rr"] for p in per) / len(per), 3),
            "recall": round(sum(p["recall"] for p in per) / len(per), 3),
            "per_query": per,
        }
    return out


def best_per_query(results: dict) -> dict:
    """How often each method is the best on a query (ties counted for each)."""
    wins = {m: 0 for m in METHODS}
    for i in range(len(results[METHODS[0]]["per_query"])):
        scores = {m: results[m]["per_query"][i]["ndcg"] for m in METHODS}
        top = max(scores.values())
        for m, s in scores.items():
            if s == top:
                wins[m] += 1
    return wins
