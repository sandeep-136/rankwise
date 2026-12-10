"""SearchLab - four retrieval methods over one small passage collection."""

import json
import os
from functools import lru_cache

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from . import evaluate, retrieval

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
STATIC = os.path.join(BASE, "static")
COMMIT = (os.environ.get("RENDER_GIT_COMMIT") or "dev")[:7]

app = FastAPI(title="SearchLab", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@lru_cache(maxsize=1)
def index() -> retrieval.Index:
    with open(os.path.join(DATA, "docs.json"), encoding="utf-8") as fh:
        docs = json.load(fh)
    return retrieval.Index(docs)


@lru_cache(maxsize=1)
def queries() -> list[dict]:
    return evaluate.load_queries()


@lru_cache(maxsize=1)
def benchmark() -> dict:
    res = evaluate.evaluate(index(), queries())
    return {"methods": res, "wins": evaluate.best_per_query(res), "queries": len(queries())}


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/api/health")
def health():
    return {"ok": True, "commit": COMMIT}


@app.get("/api/status")
def status():
    idx = index()
    return {
        "commit": COMMIT,
        "docs": idx.n,
        "vocab": len(idx.vocab),
        "queries": len(queries()),
        "methods": list(evaluate.METHODS),
        "lsa_dims": idx.lsa_dims,
    }


@app.get("/api/search")
def search(q: str = Query(default="", max_length=300),
           method: str = "bm25", top: int = 10):
    if method not in evaluate.METHODS:
        raise HTTPException(422, f"method must be one of {list(evaluate.METHODS)}")
    top = max(1, min(top, 20))
    hits = index().search(q, method=method, top=top)
    return {"query": q, "method": method, "count": len(hits), "hits": hits}


@app.get("/api/benchmark")
def bench():
    return benchmark()


@app.get("/api/queries")
def query_list():
    return {"queries": [{"q": row["q"], "relevant": len(row["rel"])} for row in queries()]}


@app.get("/api/doc/{doc_id}")
def doc(doc_id: int):
    idx = index()
    if not 0 <= doc_id < idx.n:
        raise HTTPException(404, "no such passage")
    return {"doc": doc_id, "text": idx.docs[doc_id], "terms": len(idx.tokens[doc_id])}


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(os.path.join(STATIC, "index.html"))
