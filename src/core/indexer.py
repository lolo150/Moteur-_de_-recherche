from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass


Tokenizer = Callable[[object], list[str]]


@dataclass(frozen=True)
class InvertedIndex:
    index: dict[str, dict[int, int]]
    doc_lens: list[int]
    n_docs: int
    avgdl: float
    tokenizer: Tokenizer

    @classmethod
    def build(cls, corpus: Iterable[str], tokenizer: Tokenizer) -> "InvertedIndex":
        index: defaultdict[str, defaultdict[int, int]] = defaultdict(lambda: defaultdict(int))
        doc_lens: list[int] = []

        for doc_id, document in enumerate(corpus):
            tokens = tokenizer(document)
            doc_lens.append(len(tokens))
            for token in tokens:
                index[token][doc_id] += 1

        n_docs = len(doc_lens)
        avgdl = sum(doc_lens) / n_docs if n_docs else 0.0
        clean_index = {term: dict(posting) for term, posting in index.items()}
        return cls(clean_index, doc_lens, n_docs, avgdl, tokenizer)

    def posting_list(self, term: str) -> list[int]:
        return sorted(self.index.get(term, {}).keys())
