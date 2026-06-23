from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from src.algorithms.base import SearchAlgorithm
from src.core.preprocessing import TextPreprocessor


class JaccardSearch(SearchAlgorithm):
    """Set-based document similarity using Jaccard."""

    algorithm_name = "Jaccard"

    def __init__(self, preprocessor: TextPreprocessor | None = None):
        super().__init__(preprocessor)
        self.document_token_sets: list[set[str]] = []

    def fit(
        self,
        corpus: Iterable[str],
        product_names: Iterable[str] | None = None,
    ) -> "JaccardSearch":
        self._store_corpus(corpus, product_names)
        self.document_token_sets = [set(self.preprocessor.tokens(document)) for document in self.corpus]
        return self

    def get_scores(self, query: str) -> list[float]:
        query_tokens = set(self.preprocessor.tokens(query))
        return [self.similarity(query_tokens, tokens) for tokens in self.document_token_sets]

    @staticmethod
    def similarity(query_tokens: set[str], document_tokens: set[str]) -> float:
        if not query_tokens or not document_tokens:
            return 0.0
        union = query_tokens | document_tokens
        return len(query_tokens & document_tokens) / len(union) if union else 0.0

    def get_document_details(self, query: str, doc_id: int) -> dict[str, Any]:
        query_tokens = set(self.preprocessor.tokens(query))
        document_tokens = self.document_token_sets[doc_id] if doc_id < len(self.document_token_sets) else set()
        common = sorted(query_tokens & document_tokens)
        union = sorted(query_tokens | document_tokens)
        return {
            "common_terms": ", ".join(common),
            "query_term_count": len(query_tokens),
            "document_term_count": len(document_tokens),
            "union_terms": len(union),
        }
