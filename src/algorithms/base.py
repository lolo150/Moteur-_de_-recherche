from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

from src.core.models import SearchResult
from src.core.preprocessing import TextPreprocessor


class SearchAlgorithm(ABC):
    """Common interface for document ranking algorithms."""

    algorithm_name = "Search"

    def __init__(self, preprocessor: TextPreprocessor | None = None):
        self.preprocessor = preprocessor or TextPreprocessor()
        self.corpus: list[str] = []
        self.product_names: list[str] = []

    @abstractmethod
    def fit(
        self,
        corpus: Iterable[str],
        product_names: Iterable[str] | None = None,
    ) -> "SearchAlgorithm":
        raise NotImplementedError

    @abstractmethod
    def get_scores(self, query: str) -> list[float]:
        raise NotImplementedError

    def rank(
        self,
        query: str,
        top_k: int,
        allowed_doc_ids: set[int] | None = None,
        label: str | None = None,
        query_used: str | None = None,
    ) -> list[SearchResult]:
        start = time.perf_counter()
        scores = self.get_scores(query)
        elapsed_ms = (time.perf_counter() - start) * 1000

        ranked = []
        for doc_id, score in enumerate(scores):
            if score <= 0:
                continue
            if allowed_doc_ids is not None and doc_id not in allowed_doc_ids:
                continue
            ranked.append((doc_id, float(score)))

        ranked.sort(key=lambda item: (-item[1], item[0]))
        ranked = ranked[: max(0, top_k)]
        max_score = max((score for _, score in ranked), default=0.0)
        query_tokens = list(dict.fromkeys(self.preprocessor.tokens(query)))

        results: list[SearchResult] = []
        for rank, (doc_id, score) in enumerate(ranked, start=1):
            document = self.corpus[doc_id]
            document_tokens = self.preprocessor.tokens(document)
            query_tf = sum(document_tokens.count(term) for term in query_tokens)
            percentage = (score / max_score) * 100 if max_score > 0 else 0.0
            product_name = (
                self.product_names[doc_id]
                if doc_id < len(self.product_names) and self.product_names[doc_id]
                else document[:80]
            )
            results.append(
                SearchResult(
                    algorithm=label or self.algorithm_name,
                    rank=rank,
                    doc_id=doc_id,
                    document=document,
                    product_name=product_name,
                    score=score,
                    percentage=round(percentage, 2),
                    query_tf=query_tf,
                    document_word_count=len(document_tokens),
                    document_char_count=len(document),
                    query_used=query_used or query,
                    details=self.get_document_details(query, doc_id),
                    execution_time_ms=elapsed_ms,
                )
            )
        return results

    def _store_corpus(
        self,
        corpus: Iterable[str],
        product_names: Iterable[str] | None = None,
    ) -> None:
        self.corpus = list(corpus)
        if product_names is None:
            self.product_names = [f"Document {index}" for index in range(len(self.corpus))]
        else:
            self.product_names = [str(name) for name in product_names]

    def get_document_details(self, query: str, doc_id: int) -> dict[str, Any]:
        return {}
