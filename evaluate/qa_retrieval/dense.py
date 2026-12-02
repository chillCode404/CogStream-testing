from typing import Protocol, Sequence

import torch
from torch.nn.functional import normalize

from .types import HistoryTurn, RetrievalHit, RetrievalQuery


class TextEncoder(Protocol):
    """Return one float vector per input in order, in a shared embedding space."""

    def encode_queries(self, texts: Sequence[str]) -> torch.Tensor: ...

    def encode_documents(self, qa_pairs: Sequence[tuple[str, str]]) -> torch.Tensor: ...


class DenseRetriever:
    """An exact cosine retriever with a cache scoped to one dialogue."""

    def __init__(self, encoder: TextEncoder):
        self.encoder = encoder
        self.query_embeddings: dict[str, torch.Tensor] = {}
        self.document_embeddings: dict[tuple[str, str], torch.Tensor] = {}

    @staticmethod
    def _document(turn: HistoryTurn) -> tuple[str, str]:
        return turn.question, turn.answer

    @staticmethod
    def _cache_missing(cache, inputs, encode):
        missing = list(dict.fromkeys(item for item in inputs if item not in cache))
        if missing:
            rows = torch.as_tensor(encode(missing)).detach().to(device="cpu", dtype=torch.float32)
            if rows.ndim != 2 or rows.shape[0] != len(missing):
                raise ValueError("The encoder must return one vector per input text")
            cache.update(zip(missing, normalize(rows, dim=1)))

    def prime(self, queries: Sequence[RetrievalQuery], history: Sequence[HistoryTurn]) -> None:
        """Batch known texts; retrieval eligibility still comes from the supplied history."""
        self._cache_missing(
            self.query_embeddings, (query.question for query in queries), self.encoder.encode_queries
        )
        self._cache_missing(
            self.document_embeddings, (self._document(turn) for turn in history),
            self.encoder.encode_documents,
        )

    def retrieve(
        self, query: RetrievalQuery, history: Sequence[HistoryTurn], top_k: int
    ) -> list[RetrievalHit]:
        if top_k < 0:
            raise ValueError("top_k must be nonnegative")
        earlier = [turn for turn in history if 0 <= turn.turn_id < query.turn_id]
        if not earlier or not top_k:
            return []

        self.prime([query], earlier)
        documents = torch.stack([self.document_embeddings[self._document(turn)] for turn in earlier])
        scores = (documents @ self.query_embeddings[query.question]).clamp(-1, 1).tolist()
        ranked = sorted(zip(earlier, scores), key=lambda pair: (-pair[1], pair[0].turn_id))
        return [RetrievalHit(turn.turn_id, score) for turn, score in ranked[:top_k]]
