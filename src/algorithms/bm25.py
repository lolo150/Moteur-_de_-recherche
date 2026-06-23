from __future__ import annotations

import math
from collections.abc import Callable, Iterable

from src.algorithms.base import SearchAlgorithm
from src.core.config import BM25Config
from src.core.indexer import InvertedIndex
from src.core.preprocessing import TextPreprocessor


class BM25Search(SearchAlgorithm):
    """Robertson-Sparck Jones BM25 scorer."""

    algorithm_name = "BM25"

    def __init__(
        self,
        config: BM25Config | None = None,
        preprocessor: TextPreprocessor | None = None,
        tokenizer: Callable[[object], list[str]] | None = None,
    ):
        super().__init__(preprocessor)
        self.config = config or BM25Config()
        self.tokenizer = tokenizer or self.preprocessor.tokens
        self.index: InvertedIndex | None = None
        self.idf: dict[str, float] = {}

    def fit(
        self,
        corpus: Iterable[str],
        product_names: Iterable[str] | None = None,
    ) -> "BM25Search":
        self._store_corpus(corpus, product_names)
        self.index = InvertedIndex.build(self.corpus, self.tokenizer)
        self.idf = self._precompute_idf()
        return self

    def _precompute_idf(self) -> dict[str, float]:
        if self.index is None:
            return {}
        values: dict[str, float] = {}
        for term, posting in self.index.index.items():
            df = len(posting)
            values[term] = math.log((self.index.n_docs - df + 0.5) / (df + 0.5) + 1.0)
        return values

    def get_scores(self, query: str) -> list[float]:
        if self.index is None:
            return []
        query_terms = self.tokenizer(query)
        scores = [0.0] * self.index.n_docs
        if not query_terms:
            return scores

        avgdl = self.index.avgdl if self.index.avgdl > 0 else 1.0
        k1 = float(self.config.k1)
        b = float(self.config.b)

        for term in query_terms:
            posting = self.index.index.get(term, {})
            idf = self.idf.get(term, 0.0)
            for doc_id, term_freq in posting.items():
                dl = self.index.doc_lens[doc_id]
                denominator = term_freq + k1 * (1.0 - b + b * (dl / avgdl))
                if denominator:
                    scores[doc_id] += idf * (term_freq * (k1 + 1.0)) / denominator
        return scores
