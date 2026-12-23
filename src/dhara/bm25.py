"""Small, dependency-free BM25 (Okapi) over our Bangla/English tokenizer."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .text import tokenize


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.doc_len = np.array([sum(d.values()) for d in self.docs], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean()) if len(self.docs) else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        # Postings: term -> (doc indices, term frequencies)
        post: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(self.docs):
            for t, tf in d.items():
                post.setdefault(t, []).append((i, tf))
        self.postings = {t: (np.array([p[0] for p in v]), np.array([p[1] for p in v], dtype=np.float32))
                         for t, v in post.items()}

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(len(self.docs), dtype=np.float32)
        for t in set(tokenize(query)):
            if t not in self.postings:
                continue
            idx, tf = self.postings[t]
            denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[idx] / self.avgdl)
            s[idx] += self.idf[t] * tf * (self.k1 + 1) / denom
        return s
