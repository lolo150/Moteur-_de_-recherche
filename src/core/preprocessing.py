from __future__ import annotations

import re
from collections.abc import Callable

from src.core.config import PreprocessingConfig


class TextPreprocessor:
    """Small dependency-free text preprocessor shared by all algorithms."""

    def __init__(self, config: PreprocessingConfig | None = None):
        self.config = config or PreprocessingConfig()

    def clean(self, text: object) -> str:
        if text is None:
            return ""
        return str(text).lower().strip()

    def tokenize(self, text: object) -> list[str]:
        return re.findall(r"\w+", self.clean(text))

    def tokens(self, text: object) -> list[str]:
        tokens = self.tokenize(text)
        return [token for token in (self.process_token(token) for token in tokens) if token]

    def process_token(self, token: str) -> str:
        value = token
        if self.config.use_lemmatization:
            value = self.simple_lemmatize(value)
        if self.config.use_stemming:
            value = self.simple_stem(value)
        return value

    def make_tokenizer(self) -> Callable[[object], list[str]]:
        return self.tokens

    @staticmethod
    def simple_lemmatize(token: str) -> str:
        if len(token) <= 3:
            return token
        if token.endswith("ies") and len(token) > 4:
            return token[:-3] + "y"
        if token.endswith("ves") and len(token) > 4:
            return token[:-3] + "f"
        if token.endswith(("ches", "shes", "xes", "zes")) and len(token) > 4:
            return token[:-2]
        if token.endswith("es") and len(token) > 4:
            return token[:-2]
        if token.endswith("s") and not token.endswith("ss") and len(token) > 4:
            return token[:-1]
        return token

    @staticmethod
    def simple_stem(token: str) -> str:
        if len(token) <= 3:
            return token

        suffixes = [
            "ization",
            "ational",
            "fulness",
            "ousness",
            "iveness",
            "tional",
            "ments",
            "ment",
            "ingly",
            "edly",
            "ing",
            "ed",
            "ies",
            "es",
            "s",
        ]

        for suffix in suffixes:
            if token.endswith(suffix) and len(token) > len(suffix) + 2:
                stem = token[: -len(suffix)]
                if suffix == "ies":
                    return stem + "y"
                if suffix in {"ing", "edly", "ingly"}:
                    while len(stem) >= 2 and stem[-1] == stem[-2]:
                        stem = stem[:-1]
                return stem
        return token


def word_ngrams(tokens: list[str], n: int, include_unigrams: bool = True) -> list[str]:
    if n < 1:
        raise ValueError("n must be >= 1")
    grams = list(tokens) if include_unigrams else []
    if len(tokens) >= n:
        grams.extend("_".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    return grams


def char_ngrams(text: str, n: int, include_unigrams: bool = True) -> list[str]:
    if n < 1:
        raise ValueError("n must be >= 1")
    compact = re.sub(r"\s+", "", text.lower())
    if not compact:
        return []
    grams = list(compact) if include_unigrams else []
    if len(compact) >= n:
        grams.extend(compact[i : i + n] for i in range(len(compact) - n + 1))
    return grams
