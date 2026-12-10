import json
import os
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import evaluate, main, retrieval  # noqa: E402

client = TestClient(main.app)
DOCS = [
    "Darcy refused to dance with Elizabeth at the assembly, and she laughed about it.",
    "Jane rode to Netherfield in the rain and fell ill, so Elizabeth walked over to nurse her.",
    "Mr Collins wrote a long letter about Lady Catherine and his plan to marry.",
    "Lydia talked of balls and officers, and Kitty agreed with every word.",
    "The entail of Longbourn meant the estate would pass to Mr Collins, not to the daughters.",
]


@pytest.fixture(scope="module")
def idx():
    return retrieval.Index(DOCS, lsa_dims=3)


def test_tokenize_drops_stopwords_and_short_words():
    assert retrieval.tokenize("The ball at Netherfield was a fine ball") == ["ball", "netherfield", "fine", "ball"]


def test_tfidf_rows_are_unit_norm(idx):
    norms = np.linalg.norm(idx.tfidf, axis=1)
    assert np.allclose(norms, 1.0)


def test_bm25_ranks_the_matching_passage_first(idx):
    hits = idx.search("Collins letter Lady Catherine", method="bm25", top=3)
    assert hits[0]["doc"] == 2


def test_rare_term_beats_common_term(idx):
    # "netherfield" appears once, "ball" twice
    rare = idx.bm25_scores("netherfield")
    common = idx.bm25_scores("ball")
    assert rare.max() > common.max()


def test_lsa_shape(idx):
    docs_k, basis, k = idx.lsa()
    assert k == 3
    assert docs_k.shape == (5, 3) and basis.shape == (3, len(idx.vocab))


def test_search_is_sorted_and_positive(idx):
    hits = idx.search("Elizabeth Jane", method="tfidf", top=5)
    scores = [h["score"] for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert all(s > 0 for s in scores)


def test_unknown_word_returns_nothing(idx):
    assert idx.search("zeppelin", method="bm25") == []


def test_unknown_method_raises(idx):
    with pytest.raises(ValueError):
        idx.search("darcy", method="magic")


def test_hybrid_only_reranks_what_bm25_or_lsa_found(idx):
    hits = idx.search("Elizabeth Netherfield rain", method="hybrid", top=3)
    pool = {h["doc"] for h in idx.search("Elizabeth Netherfield rain", method="bm25", top=5)}
    pool |= {h["doc"] for h in idx.search("Elizabeth Netherfield rain", method="lsa", top=5)}
    assert {h["doc"] for h in hits} <= pool


def test_ndcg_perfect_and_reversed():
    rel = {1: 2, 2: 1}
    assert evaluate.ndcg_at_k([1, 2], rel, 10) == 1.0
    assert evaluate.ndcg_at_k([2, 1], rel, 10) < 1.0
    assert evaluate.ndcg_at_k([], rel, 10) == 0.0


def test_reciprocal_rank_and_recall():
    rel = {3: 2, 4: 1}
    assert evaluate.reciprocal_rank([1, 2, 3], rel) == pytest.approx(1 / 3)
    assert evaluate.reciprocal_rank([1, 2], rel) == 0.0
    assert evaluate.recall_at_k([3], rel, 10) == 0.5
    assert evaluate.recall_at_k([3, 4], rel, 10) == 1.0


def test_benchmark_covers_every_method_and_query():
    d = main.benchmark()
    assert set(d["methods"]) == set(evaluate.METHODS)
    n = d["queries"]
    for m in evaluate.METHODS:
        assert len(d["methods"][m]["per_query"]) == n
        assert 0 <= d["methods"][m]["ndcg"] <= 1
    assert sum(d["wins"].values()) >= n


def test_api_search_shape():
    r = client.get("/api/search", params={"q": "Darcy dance", "method": "bm25", "top": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["method"] == "bm25" and body["count"] == len(body["hits"])
    assert all({"doc", "score", "text", "matched"} <= set(h) for h in body["hits"])


def test_api_search_rejects_unknown_method():
    assert client.get("/api/search", params={"q": "darcy", "method": "bm42"}).status_code == 422


def test_api_status_and_doc():
    s = client.get("/api/status").json()
    assert s["docs"] == 200 and s["queries"] == 20
    assert set(s["methods"]) == set(evaluate.METHODS)
    assert client.get("/api/doc/0").status_code == 200
    assert client.get("/api/doc/9999").status_code == 404


def test_api_benchmark_and_queries():
    b = client.get("/api/benchmark").json()
    assert b["queries"] == 20
    qs = client.get("/api/queries").json()["queries"]
    assert len(qs) == 20 and all(row["relevant"] >= 1 for row in qs)
    with open(os.path.join(main.DATA, "queries.json"), encoding="utf-8") as fh:
        raw = json.load(fh)
    assert len(raw["queries"]) == len(qs)
