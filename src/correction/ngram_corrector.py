from __future__ import annotations

import time
from collections import Counter
from collections.abc import Iterable

from src.core.models import SuggestionResult
from src.core.preprocessing import char_ngrams
from src.correction.base import SuggestionAlgorithm
from src.correction.levenshtein import extract_words, levenshtein_distance


def ngram_similarity(left: str, right: str, n: int = 3) -> float:
    left_grams = set(char_ngrams(left, n, include_unigrams=True))
    right_grams = set(char_ngrams(right, n, include_unigrams=True))
    if not left_grams or not right_grams:
        return 0.0
    return len(left_grams & right_grams) / len(left_grams | right_grams)


class NGramCorrector(SuggestionAlgorithm):
    """Suggestion by character n-gram similarity."""

    method_name = "NGram"

    def __init__(self, n: int = 3):
        self.n = n
        self.lexicon: set[str] = set()
        self.word_frequency: Counter[str] = Counter()

    def fit(self, corpus: Iterable[str]) -> "NGramCorrector":
        for document in corpus:
            self.word_frequency.update(extract_words(document))
        self.lexicon = set(self.word_frequency)
        return self

    def suggest(self, query: str, limit: int = 5) -> list[SuggestionResult]:
        start = time.perf_counter()
        words = extract_words(query)
        if not words:
            return []

        prefix = words[:-1]
        target = words[-1]
        candidates = self.suggest_word(target, limit=limit)
        elapsed_ms = (time.perf_counter() - start) * 1000

        results = []
        for rank, (candidate, score, similarity) in enumerate(candidates, start=1):
            suggestion = " ".join(prefix + [candidate])
            distance = levenshtein_distance(target, candidate)
            results.append(
                SuggestionResult(
                    method=self.method_name,
                    rank=rank,
                    query=query,
                    suggestion=suggestion,
                    ngram_score=score,
                    ngram_similarity=similarity,
                    levenshtein_distance=float(distance),
                    levenshtein_similarity=max(0.0, 1.0 - distance / max(len(target), len(candidate), 1)),
                    execution_time_ms=elapsed_ms,
                )
            )
        return results

    def correct_query(self, query: str) -> str:
        corrected = []
        for word in extract_words(query):
            suggestions = self.suggest_word(word, limit=1)
            corrected.append(suggestions[0][0] if suggestions else word)
        return " ".join(corrected)

    def suggest_word(self, word: str, limit: int = 5) -> list[tuple[str, float, float]]:
        word = (word or "").lower().strip()
        if not word:
            return []
        max_frequency = max(self.word_frequency.values(), default=1)
        candidates = []
        for candidate in self.lexicon:
            if abs(len(candidate) - len(word)) > 4:
                continue
            similarity = ngram_similarity(word, candidate, self.n)
            if similarity <= 0:
                continue
            frequency_score = self.word_frequency[candidate] / max_frequency
            length_penalty = abs(len(candidate) - len(word)) / max(len(candidate), len(word), 1)
            score = (0.75 * similarity) + (0.20 * frequency_score) - (0.05 * length_penalty)
            candidates.append((candidate, score, similarity))
        candidates.sort(key=lambda item: (-item[1], -item[2], -self.word_frequency[item[0]], item[0]))
        return candidates[:limit]
