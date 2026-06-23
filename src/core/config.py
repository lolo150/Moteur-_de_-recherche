from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


BooleanOperator = Literal["NONE", "AND", "OR"]
NGramMode = Literal["word", "char"]


@dataclass(frozen=True)
class PreprocessingConfig:
    use_stemming: bool = False
    use_lemmatization: bool = False


@dataclass(frozen=True)
class BM25Config:
    k1: float = 1.5
    b: float = 0.75


@dataclass(frozen=True)
class NGramConfig:
    n: int = 3
    mode: NGramMode = "word"
    include_unigrams: bool = True


@dataclass(frozen=True)
class SearchConfig:
    selected_algorithms: list[str] = field(default_factory=lambda: ["BM25", "TF-IDF"])
    top_k: int = 5
    boolean_operator: BooleanOperator = "NONE"
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    bm25: BM25Config = field(default_factory=BM25Config)
    ngram: NGramConfig = field(default_factory=NGramConfig)
    levenshtein_max_distance: int = 3
