from __future__ import annotations

from collections.abc import Iterable

from src.algorithms.base import SearchAlgorithm
from src.core.config import NGramConfig
from src.core.preprocessing import TextPreprocessor, char_ngrams, word_ngrams


class NGramSearch(SearchAlgorithm):
    """Search documents by n-gram set similarity."""

    algorithm_name = "NGram"

    def __init__(
        self,
        config: NGramConfig | None = None,
        preprocessor: TextPreprocessor | None = None,
    ):
        super().__init__(preprocessor)
        self.config = config or NGramConfig()
        self.document_grams: list[set[str]] = []

    def fit(
        self,
        corpus: Iterable[str],
        product_names: Iterable[str] | None = None,
    ) -> "NGramSearch":
        self._store_corpus(corpus, product_names)
        self.document_grams = [set(self.ngrams(document)) for document in self.corpus]
        return self

    def get_scores(self, query: str) -> list[float]:
        query_grams = set(self.ngrams(query))
        if not query_grams:
            return [0.0] * len(self.document_grams)
        scores = []
        for grams in self.document_grams:
            union = query_grams | grams
            scores.append(len(query_grams & grams) / len(union) if union else 0.0)
        return scores

    def ngrams(self, text: str) -> list[str]:
        if self.config.mode == "char":
            prepared = " ".join(self.preprocessor.tokens(text))
            return char_ngrams(prepared, self.config.n, self.config.include_unigrams)
        return word_ngrams(self.preprocessor.tokens(text), self.config.n, self.config.include_unigrams)
