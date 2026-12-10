"""Retrieval methods for a small passage collection, written from scratch.

Four rankers, all deterministic and inspectable:
  tfidf   - sublinear tf, smoothed idf, cosine
  bm25    - Robertson/Sparck Jones with k1=1.5, b=0.75
  lsa     - truncated SVD of the tf-idf matrix (latent semantic analysis)
  hybrid  - reciprocal rank fusion of bm25 and lsa

No external services and no model downloads: NumPy is the only dependency.
"""

import math
import re
from collections import Counter

import numpy as np

STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below
between both but by could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more
most my myself no nor not now of off on once only or other our ours ourselves out over own same
she should so some such than that the their theirs them themselves then there these they this
those through to too under until up very was we were what when where which while who whom why
will with would you your yours yourself yourselves shall may might must can upon one two three
""".split())

_WORD = re.compile(r"[a-z][a-z']+")


def tokenize(text: str) -> list[str]:
    return [w.strip("'") for w in _WORD.findall(text.lower())
            if w.strip("'") and w.strip("'") not in STOPWORDS and len(w.strip("'")) > 1]


def terms_of(docs: list[str]) -> list[list[str]]:
    return [tokenize(d) for d in docs]


class Index:
    """Term-document statistics shared by every ranker."""

    def __init__(self, docs: list[str], lsa_dims: int = 60):
        self.docs = docs
        self.tokens = terms_of(docs)
        self.n = len(docs)
        vocab = sorted({t for toks in self.tokens for t in toks})
        self.vocab = {t: i for i, t in enumerate(vocab)}
        self.tf = np.zeros((self.n, len(vocab)), dtype=np.float64)
        for i, toks in enumerate(self.tokens):
            for t, c in Counter(toks).items():
                self.tf[i, self.vocab[t]] = c
        df = (self.tf > 0).sum(axis=0)
        self.df = df
        self.idf = np.log((self.n + 1) / (df + 1)) + 1.0
        self.tfidf = self._weighted()
        self.avg_len = float(sum(len(t) for t in self.tokens)) / max(1, self.n)
        self.doc_len = np.array([len(t) for t in self.tokens], dtype=np.float64)
        self._lsa = None
        self.lsa_dims = lsa_dims

    def _weighted(self) -> np.ndarray:
        """Sublinear tf times smoothed idf, each row L2-normalised."""
        sub = np.where(self.tf > 0, 1.0 + np.log(np.maximum(self.tf, 1.0)), 0.0)
        mat = sub * self.idf
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.where(norms == 0, 1.0, norms)

    # ---------- rankers ----------

    def tfidf_scores(self, query: str) -> np.ndarray:
        q = tokenize(query)
        if not q:
            return np.zeros(self.n)
        vec = np.zeros(len(self.vocab))
        for t, c in Counter(q).items():
            if t in self.vocab:
                vec[self.vocab[t]] = (1.0 + math.log(c)) * self.idf[self.vocab[t]]
        norm = np.linalg.norm(vec)
        if norm == 0:
            return np.zeros(self.n)
        return self.tfidf @ (vec / norm)

    def bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q = tokenize(query)
        scores = np.zeros(self.n)
        if not q:
            return scores
        for t in dict.fromkeys(q):
            col = self.vocab.get(t)
            if col is None:
                continue
            df = self.df[col]
            idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            tf = self.tf[:, col]
            denom = tf + k1 * (1 - b + b * self.doc_len / max(self.avg_len, 1e-9))
            scores += idf * (tf * (k1 + 1)) / np.where(denom == 0, 1e-9, denom)
        return scores

    def lsa(self):
        """Truncated SVD of the tf-idf matrix, computed once."""
        if self._lsa is None:
            k = min(self.lsa_dims, min(self.tfidf.shape) - 1)
            u, s, vt = np.linalg.svd(self.tfidf, full_matrices=False)
            self._lsa = (u[:, :k] * s[:k], vt[:k, :], k)  # doc vectors, term basis
        return self._lsa

    def lsa_scores(self, query: str) -> np.ndarray:
        docs_k, basis, k = self.lsa()
        q = tokenize(query)
        if not q:
            return np.zeros(self.n)
        qvec = np.zeros(len(self.vocab))
        for t, c in Counter(q).items():
            if t in self.vocab:
                qvec[self.vocab[t]] = (1.0 + math.log(c)) * self.idf[self.vocab[t]]
        q_latent = qvec @ basis.T
        qn = np.linalg.norm(q_latent)
        dn = np.linalg.norm(docs_k, axis=1)
        if qn == 0:
            return np.zeros(self.n)
        return (docs_k @ q_latent) / np.where(dn == 0, 1.0, dn * qn)

    def hybrid_scores(self, query: str, k: int = 60) -> np.ndarray:
        """Reciprocal rank fusion of bm25 and lsa: ranks, not raw scores."""
        fused = np.zeros(self.n)
        for scores in (self.bm25_scores(query), self.lsa_scores(query)):
            # stable sort: equal scores keep document order, so the fusion is
            # reproducible (the browser demo ranks ties the same way)
            order = np.argsort(-scores, kind="stable")
            for rank, doc in enumerate(order):
                fused[doc] += 1.0 / (k + rank + 1)
        return fused

    def search(self, query: str, method: str = "bm25", top: int = 10) -> list[dict]:
        scorer = {
            "tfidf": self.tfidf_scores,
            "bm25": self.bm25_scores,
            "lsa": self.lsa_scores,
            "hybrid": self.hybrid_scores,
        }.get(method)
        if scorer is None:
            raise ValueError(f"unknown method {method!r}")
        scores = scorer(query)
        order = np.argsort(-scores, kind="stable")[:top]
        q_terms = set(tokenize(query))
        out = []
        for doc in order:
            if scores[doc] <= 0:
                continue
            text = self.docs[doc]
            out.append({
                "doc": int(doc),
                "score": round(float(scores[doc]), 4),
                "text": text,
                "matched": sorted({t for t in q_terms if t in set(self.tokens[doc])}),
            })
        return out
