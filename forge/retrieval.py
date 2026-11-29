"""Retrieval over the chunked corpus: BM25, embeddings, or both.

Which one wins is corpus-dependent, which is exactly why the generator picks
the strategy per brief rather than this module hard-coding one. BM25 is strong
on the keyword-heavy questions a catalogue produces ("part number RX-240");
embeddings win on paraphrase ("how long is parental leave" vs a document that
says "caregiver absence entitlement"). Hybrid is the default because the
failure modes are complementary, and `retrieval_miss` is the single most
common cause of a failing eval case.

Fusion is Reciprocal Rank Fusion rather than score addition: BM25 scores and
cosine similarities live on different scales, and normalising them against
each other introduces its own distortion. RRF only uses rank order, so it
sidesteps the problem.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from forge.docs import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass
class Hit:
    chunk: Chunk
    score: float

    @property
    def source(self) -> str:
        return self.chunk.doc_name


class Retriever:
    """Builds whichever indexes the configured strategy needs.

    Embeddings are optional at runtime: if the embedding model is missing or
    the server is down, this falls back to BM25 and records that it did, so
    the report can say so rather than quietly scoring a degraded run as if it
    were the configured one.
    """

    def __init__(
        self,
        chunks: list[Chunk],
        strategy: str = "hybrid",
        embed_model: str = "nomic-embed-text",
    ):
        if not chunks:
            raise ValueError("cannot build a retriever over zero chunks")
        self.chunks = chunks
        self.requested_strategy = strategy
        self.strategy = strategy
        self.degraded_reason: str | None = None

        self._bm25 = None
        self._vectors: list[list[float]] | None = None

        if strategy in ("bm25", "hybrid"):
            self._build_bm25()
        if strategy in ("embedding", "hybrid"):
            try:
                self._build_embeddings(embed_model)
            except Exception as exc:
                self.degraded_reason = (
                    f"embeddings unavailable ({exc.__class__.__name__}: {exc}); "
                    "fell back to BM25"
                )
                self.strategy = "bm25"
                if self._bm25 is None:
                    self._build_bm25()

    # -- index construction ----------------------------------------------

    def _build_bm25(self) -> None:
        from rank_bm25 import BM25Okapi

        self._bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks])

    def _build_embeddings(self, embed_model: str) -> None:
        from forge.llm import embed

        self._vectors = embed([c.text for c in self.chunks], model=embed_model)

    # -- search ------------------------------------------------------------

    def _bm25_ranking(self, query: str) -> list[int]:
        scores = self._bm25.get_scores(tokenize(query))
        return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    def _embedding_ranking(self, query: str, embed_model: str) -> list[int]:
        from forge.llm import embed

        qv = embed([query], model=embed_model)[0]
        sims = [self._cosine(qv, v) for v in self._vectors]
        return sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na and nb else 0.0

    def search(self, query: str, top_k: int = 5, embed_model: str = "nomic-embed-text") -> list[Hit]:
        if self.strategy == "bm25":
            order = self._bm25_ranking(query)
            scores = self._bm25.get_scores(tokenize(query))
            return [Hit(self.chunks[i], float(scores[i])) for i in order[:top_k]]

        if self.strategy == "embedding":
            order = self._embedding_ranking(query, embed_model)
            return [Hit(self.chunks[i], 1.0 / (1 + r)) for r, i in enumerate(order[:top_k])]

        # hybrid: reciprocal rank fusion over both orderings
        k = 60.0
        fused: dict[int, float] = {}
        for ranking in (self._bm25_ranking(query), self._embedding_ranking(query, embed_model)):
            for rank, idx in enumerate(ranking):
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (k + rank + 1)
        best = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        return [Hit(self.chunks[i], s) for i, s in best]

    def context_for(self, query: str, top_k: int = 5) -> tuple[str, list[str]]:
        """Return the prompt-ready context block and the sources it came from."""
        hits = self.search(query, top_k=top_k)
        blocks = [f"[source: {h.source}]\n{h.chunk.text}" for h in hits]
        sources = list(dict.fromkeys(h.source for h in hits))
        return "\n\n---\n\n".join(blocks), sources
