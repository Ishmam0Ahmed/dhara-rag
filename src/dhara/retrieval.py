"""The retriever ladder: BM25 -> dense -> hybrid (RRF) -> hybrid + cross-encoder rerank.

All retrievers return chunk indices; `to_sections` collapses them to unique
section keys (language-independent), which is what the metrics score.
"""
from __future__ import annotations

import gc
import time

import numpy as np

from .bm25 import BM25


def free_gpu() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _maybe_half(module) -> None:
    """fp16 on GPU: ~2x faster on T4 and plenty accurate for retrieval scoring."""
    try:
        import torch

        if module is not None and torch.cuda.is_available():
            module.half()
    except Exception:  # noqa: BLE001
        pass


class DenseEncoder:
    """Sentence-Transformers wrapper that knows each model's query/passage prefixes."""

    def __init__(self, model_name: str, device: str | None = None, max_seq_length: int = 1024):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = min(max_seq_length, self.model.max_seq_length or max_seq_length)
        _maybe_half(self.model)
        low = model_name.lower()
        self.q_prefix, self.p_prefix = ("query: ", "passage: ") if "e5" in low else ("", "")

    def encode(self, texts: list[str], is_query: bool, batch_size: int = 32) -> np.ndarray:
        prefix = self.q_prefix if is_query else self.p_prefix
        emb = self.model.encode([prefix + t for t in texts], batch_size=batch_size, normalize_embeddings=True,
                                convert_to_numpy=True, show_progress_bar=len(texts) > 500)
        return emb.astype(np.float32)

    def close(self) -> None:
        del self.model
        free_gpu()


class Reranker:
    def __init__(self, model_name: str, device: str | None = None, max_length: int = 1024):
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.model = CrossEncoder(model_name, device=device, max_length=max_length)
        _maybe_half(getattr(self.model, "model", None))

    def score(self, query: str, passages: list[str], batch_size: int = 16) -> np.ndarray:
        if not passages:
            return np.zeros(0, dtype=np.float32)
        s = self.model.predict([(query, p) for p in passages], batch_size=batch_size, show_progress_bar=False)
        return np.asarray(s, dtype=np.float32)

    def close(self) -> None:
        del self.model
        free_gpu()


def rrf(rankings: list[np.ndarray], k: int = 60, top: int = 100) -> np.ndarray:
    """Reciprocal rank fusion of several ranked index lists."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for r, idx in enumerate(ranking[:top]):
            scores[int(idx)] = scores.get(int(idx), 0.0) + 1.0 / (k + r + 1)
    return np.array(sorted(scores, key=lambda i: -scores[i]), dtype=np.int64)


def _top(scores: np.ndarray, k: int, mask: np.ndarray | None) -> np.ndarray:
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    k = min(k, int(np.isfinite(scores).sum()) if mask is not None else len(scores))
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]


class Ladder:
    """Holds the indexes; dense query embeddings are passed in (pre-computed in batch)."""

    def __init__(self, chunks: list[dict], dense_emb: dict[str, np.ndarray]):
        self.chunks = chunks
        self.bm25 = BM25([c["index_text"] for c in chunks])
        self.dense_emb = dense_emb  # name -> (n_chunks, dim)
        self.langs = np.array([c["lang"] for c in chunks])

    def mask_for(self, lang_only: str | None) -> np.ndarray | None:
        return None if lang_only is None else (self.langs == lang_only)

    def bm25_rank(self, q: str, k: int, mask=None) -> np.ndarray:
        return _top(self.bm25.scores(q), k, mask)

    def dense_rank(self, name: str, q_emb: np.ndarray, k: int, mask=None) -> np.ndarray:
        return _top(self.dense_emb[name] @ q_emb, k, mask)

    def hybrid_rank(self, q: str, name: str, q_emb: np.ndarray, k: int, mask=None, pool: int = 100) -> np.ndarray:
        return rrf([self.bm25_rank(q, pool, mask), self.dense_rank(name, q_emb, pool, mask)], top=pool)[:k]

    def rerank(self, q: str, cand: np.ndarray, reranker: Reranker, k: int) -> np.ndarray:
        texts = [self.chunks[i]["index_text"][:2000] for i in cand]
        s = reranker.score(q, texts)
        return cand[np.argsort(-s)][:k]

    def to_sections(self, ranked: np.ndarray, k: int | None = None) -> list[str]:
        out, seen = [], set()
        for i in ranked:
            g = self.chunks[int(i)]["gold_key"]
            if g not in seen:
                seen.add(g)
                out.append(g)
            if k and len(out) >= k:
                break
        return out


def timed(fn, *a, **kw):
    t0 = time.perf_counter()
    r = fn(*a, **kw)
    return r, (time.perf_counter() - t0) * 1000
