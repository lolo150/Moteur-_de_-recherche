from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SearchResult:
    algorithm: str
    rank: int
    doc_id: int
    document: str
    product_name: str
    score: float
    percentage: float
    query_tf: int
    document_word_count: int
    document_char_count: int
    query_used: str
    details: dict[str, Any] = field(default_factory=dict)
    execution_time_ms: float | None = None


@dataclass(frozen=True)
class SuggestionResult:
    method: str
    rank: int
    query: str
    suggestion: str
    ngram_score: float | None = None
    ngram_similarity: float | None = None
    levenshtein_distance: float | None = None
    levenshtein_similarity: float | None = None
    execution_time_ms: float | None = None


@dataclass(frozen=True)
class SearchComparisonResult:
    results_by_algorithm: dict[str, list[SearchResult]]
    global_rows: list[dict[str, Any]]
    pairwise_metrics: list[dict[str, Any]]


@dataclass(frozen=True)
class SuggestionComparisonResult:
    suggestions_by_algorithm: dict[str, list[SuggestionResult]]
    pairwise_metrics: list[dict[str, Any]]
