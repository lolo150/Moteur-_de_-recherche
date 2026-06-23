from __future__ import annotations

from collections.abc import Iterable

from src.core.config import BooleanOperator
from src.core.indexer import InvertedIndex
from src.core.preprocessing import TextPreprocessor


class BooleanFilter:
    """AND/OR filter built from posting lists."""

    def __init__(self, preprocessor: TextPreprocessor | None = None):
        self.preprocessor = preprocessor or TextPreprocessor()
        self.index: InvertedIndex | None = None

    def fit(self, corpus: Iterable[str]) -> "BooleanFilter":
        self.index = InvertedIndex.build(list(corpus), self.preprocessor.tokens)
        return self

    def filter(self, query: str, operator: BooleanOperator) -> set[int]:
        if self.index is None:
            return set()
        operator = operator.upper()  # type: ignore[assignment]
        all_doc_ids = set(range(self.index.n_docs))
        if operator == "NONE":
            return all_doc_ids

        terms = list(dict.fromkeys(self.preprocessor.tokens(query)))
        if not terms:
            return set()

        posting_sets = [set(self.index.posting_list(term)) for term in terms]
        if operator == "AND":
            if any(not posting for posting in posting_sets):
                return set()
            return set.intersection(*posting_sets) if posting_sets else set()
        if operator == "OR":
            return set.union(*posting_sets) if posting_sets else set()
        raise ValueError("operator must be NONE, AND, or OR")
