from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

from src.core.models import SuggestionResult


class SuggestionAlgorithm(ABC):
    """Common interface for correction and suggestion algorithms."""

    method_name = "Suggestion"

    @abstractmethod
    def fit(self, corpus: Iterable[str]) -> "SuggestionAlgorithm":
        raise NotImplementedError

    @abstractmethod
    def suggest(self, query: str, limit: int) -> list[SuggestionResult]:
        raise NotImplementedError

    @abstractmethod
    def correct_query(self, query: str) -> str:
        raise NotImplementedError
