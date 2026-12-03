"""Policy retrieval: chunking strategies, BM25, dense, hybrid (RRF) and cross-encoder re-ranking."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

POLICY_DIR = Path(__file__).resolve().parents[1] / "data" / "policies"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class Chunk:
    cid: str          # "<policy>#<section>#<n>"
    policy: str
    section: str
    text: str         # text that is indexed
    raw: str          # text shown to the LLM


def load_policies() -> dict[str, tuple[str, dict[str, str]]]:
    out = {}
    for p in sorted(POLICY_DIR.glob("*.md")):
        md = p.read_text()
        title = md.splitlines()[0].lstrip("# ").strip()
        secs = {}
        for block in md.split("\n## ")[1:]:
            name, _, body = block.partition("\n")
            secs[name.strip()] = body.strip()
        out[p.stem] = (title, secs)
    return out


def chunk_corpus(strategy: str = "section_ctx", size: int = 60) -> list[Chunk]:
    """strategies:
    fixed        – fixed-size word windows over the whole document, no headers (common naive default)
    section      – one chunk per policy section
    section_ctx  – section chunks prefixed with a contextual header (payer | procedure | section)
    """
    chunks: list[Chunk] = []
    for pid, (title, secs) in load_policies().items():
        if strategy == "fixed":
            words: list[tuple[str, str]] = [(w, s) for s, t in secs.items() for w in t.split()]
            for i in range(0, len(words), size):
                win = words[i:i + size]
                sec = max({s for _, s in win}, key=lambda s: sum(1 for _, x in win if x == s))
                txt = " ".join(w for w, _ in win)
                chunks.append(Chunk(f"{pid}#{sec}#{i // size}", pid, sec, txt, txt))
        else:
            for sec, txt in secs.items():
                header = f"[{title} | {sec}] " if strategy == "section_ctx" else ""
                chunks.append(Chunk(f"{pid}#{sec}#0", pid, sec, header + txt, header + txt))
    return chunks


_tok = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)?")
_STOP = set("a an the of for to and or in on with is are be by when what does do which under before need".split())


def tokenize(s: str) -> list[str]:
    return [t for t in _tok.findall(s.lower()) if t not in _STOP]


@lru_cache(maxsize=2)
def _embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL)


class Retriever:
    def __init__(self, strategy: str = "section_ctx"):
        self.strategy = strategy
        self.chunks = chunk_corpus(strategy)
        self.bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])
        self._emb = None

    @property
    def emb(self) -> np.ndarray:
        if self._emb is None:
            self._emb = _embedder().encode([c.text for c in self.chunks], normalize_embeddings=True,
                                           batch_size=64, show_progress_bar=False)
        return self._emb

    def bm25_search(self, q: str, k: int = 50) -> list[int]:
        s = self.bm25.get_scores(tokenize(q))
        return list(np.argsort(-s)[:k])

    def dense_search(self, q: str, k: int = 50) -> list[int]:
        qv = _embedder().encode(["Represent this sentence for searching relevant passages: " + q],
                                normalize_embeddings=True, show_progress_bar=False)[0]
        return list(np.argsort(-(self.emb @ qv))[:k])

    @staticmethod
    def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
        score: dict[int, float] = {}
        for r in rankings:
            for rank, idx in enumerate(r):
                score[idx] = score.get(idx, 0.0) + 1.0 / (k + rank + 1)
        return sorted(score, key=lambda i: -score[i])

    def search(self, q: str, mode: str = "hybrid_rerank", k: int = 10, payer_filter: str | None = None) -> list[Chunk]:
        if mode == "bm25":
            idx = self.bm25_search(q)
        elif mode == "dense":
            idx = self.dense_search(q)
        else:
            idx = self.rrf([self.bm25_search(q), self.dense_search(q)])
        if payer_filter:  # metadata filter, e.g. payer known from the extracted member ID
            idx = [i for i in idx if self.chunks[i].policy.startswith(payer_filter + "-")]
        if mode == "hybrid_rerank":
            cand = idx[:30]
            scores = _reranker().predict([(q, self.chunks[i].text) for i in cand], show_progress_bar=False)
            idx = [cand[i] for i in np.argsort(-scores)] + idx[30:]
        return [self.chunks[i] for i in idx[:k]]
