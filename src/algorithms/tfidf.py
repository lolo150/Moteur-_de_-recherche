from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable

from src.algorithms.base import SearchAlgorithm
from src.core.preprocessing import TextPreprocessor


class TfidfSearch(SearchAlgorithm):
    """Dependency-free TF-IDF scorer with optional cosine normalization."""

    algorithm_name = "TF-IDF"

    def __init__(self, preprocessor: TextPreprocessor | None = None, use_cosine: bool = True):
        super().__init__(preprocessor)
        self.use_cosine = use_cosine
        self.idf: dict[str, float] = {}
        self.doc_vectors: list[dict[str, float]] = []
        self.doc_norms: list[float] = []

    def fit(
        self,
        corpus: Iterable[str],
        product_names: Iterable[str] | None = None,
    ) -> "TfidfSearch":
        self._store_corpus(corpus, product_names)
        tokenized_docs = [self.preprocessor.tokens(document) for document in self.corpus]
        doc_count = len(tokenized_docs)
        df = Counter(token for tokens in tokenized_docs for token in set(tokens))
        self.idf = {
            token: math.log((doc_count + 1) / (frequency + 1)) + 1
            for token, frequency in df.items()
        }
        self.doc_vectors = [self._vectorize_tokens(tokens) for tokens in tokenized_docs]
        self.doc_norms = [self._norm(vector) for vector in self.doc_vectors]
        return self

    def get_scores(self, query: str) -> list[float]:
        query_vector = self._vectorize_tokens(self.preprocessor.tokens(query))
        if not query_vector:
            return [0.0] * len(self.doc_vectors)
        query_norm = self._norm(query_vector)
        scores: list[float] = []
        for doc_vector, doc_norm in zip(self.doc_vectors, self.doc_norms):
            score = self._dot(query_vector, doc_vector)
            if self.use_cosine and query_norm > 0 and doc_norm > 0:
                score /= query_norm * doc_norm
            scores.append(score)
        return scores

    def _vectorize_tokens(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        counts = Counter(tokens)
        doc_len = len(tokens)
        return {
            token: (frequency / doc_len) * self.idf.get(token, 0.0)
            for token, frequency in counts.items()
        }

    @staticmethod
    def _dot(left: dict[str, float], right: dict[str, float]) -> float:
        if len(left) > len(right):
            left, right = right, left
        return sum(value * right.get(token, 0.0) for token, value in left.items())

    @staticmethod
    def _norm(vector: dict[str, float]) -> float:
        return math.sqrt(sum(value * value for value in vector.values()))
