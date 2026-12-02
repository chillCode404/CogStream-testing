from dataclasses import dataclass
from typing import Protocol, Sequence


@dataclass(frozen=True)
class RetrievalQuery:
    turn_id: int
    question: str
    event_time_s: float


@dataclass(frozen=True)
class HistoryTurn:
    turn_id: int
    question: str
    answer: str
    event_time_s: float


@dataclass(frozen=True)
class RetrievalHit:
    turn_id: int
    score: float | None = None


class QARetriever(Protocol):
    def retrieve(
        self, query: RetrievalQuery, history: Sequence[HistoryTurn], top_k: int
    ) -> list[RetrievalHit]: ...
