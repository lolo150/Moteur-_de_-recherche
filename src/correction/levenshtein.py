from __future__ import annotations

import re
import time
from collections import Counter, defaultdict
from collections.abc import Iterable

from src.core.models import SuggestionResult
from src.correction.base import SuggestionAlgorithm


def extract_words(text: object) -> list[str]:
    if text is None:
        return []
    return re.findall(r"\w+", str(text).lower())


def levenshtein_distance(left: str, right: str) -> int:
    if left == right:
        return 0
    if not left:
        return len(right)
    if not right:
        return len(left)
    if len(left) < len(right):
        left, right = right, left

    previous = list(range(len(right) + 1))
    for i, char_left in enumerate(left, start=1):
        current = [i]
        for j, char_right in enumerate(right, start=1):
            insertion = current[j - 1] + 1
            deletion = previous[j] + 1
            substitution = previous[j - 1] + (char_left != char_right)
            current.append(min(insertion, deletion, substitution))
        previous = current
    return previous[-1]


class LevenshteinCorrector(SuggestionAlgorithm):
    """Brute-force Levenshtein corrector with length buckets."""

    method_name = "Levenshtein"

    def __init__(self, max_distance: int = 3):
        self.max_distance = max_distance
        self.lexicon: set[str] = set()
        self.word_frequency: Counter[str] = Counter()
        self.words_by_length: defaultdict[int, set[str]] = defaultdict(set)

    def fit(self, corpus: Iterable[str]) -> "LevenshteinCorrector":
        for document in corpus:
            words = extract_words(document)
            self.word_frequency.update(words)
            for word in words:
                if word not in self.lexicon:
                    self.lexicon.add(word)
                    self.words_by_length[len(word)].add(word)
        return self

    def suggest(self, query: str, limit: int = 5) -> list[SuggestionResult]:
        start = time.perf_counter()
        words = extract_words(query)
        if not words:
            return []

        prefix_words = [self.correct_word(word, limit=1)[0] if self.correct_word(word, limit=1) else word for word in words[:-1]]
        last_word = words[-1]
        corrections = self.correct_word(last_word, limit=limit)
        elapsed_ms = (time.perf_counter() - start) * 1000

        results = []
        for rank, correction in enumerate(corrections, start=1):
            suggestion = " ".join(prefix_words + [correction])
            distance = levenshtein_distance(last_word, correction)
            results.append(
                SuggestionResult(
                    method=self.method_name,
                    rank=rank,
                    query=query,
                    suggestion=suggestion,
                    levenshtein_distance=float(distance),
                    levenshtein_similarity=self.normalized_similarity(last_word, correction),
                    execution_time_ms=elapsed_ms,
                )
            )
        return results

    def correct_query(self, query: str) -> str:
        corrected = []
        for word in extract_words(query):
            candidates = self.correct_word(word, limit=1)
            corrected.append(candidates[0] if candidates else word)
        return " ".join(corrected)

    def correct_word(self, word: str, limit: int = 1) -> list[str]:
        word = (word or "").lower().strip()
        if not word:
            return []

        candidates: list[tuple[str, int, int]] = []
        min_len = max(1, len(word) - self.max_distance)
        max_len = len(word) + self.max_distance
        for length in range(min_len, max_len + 1):
            for candidate in self.words_by_length.get(length, set()):
                distance = levenshtein_distance(word, candidate)
                if distance <= self.max_distance:
                    candidates.append((candidate, distance, self.word_frequency[candidate]))

        if not candidates:
            return [word] if word in self.lexicon else []

        candidates.sort(key=lambda item: (item[1], -item[2], item[0]))
        exact_frequency = self.word_frequency.get(word, 0)
        if candidates[0][0] == word and exact_frequency < 5:
            better = [
                item
                for item in candidates
                if item[0] != word
                and item[1] <= self.max_distance
                and item[2] >= max(5, exact_frequency * 5)
            ]
            if better:
                candidates = better + [item for item in candidates if item not in better]

        return [candidate for candidate, _, _ in candidates[:limit]]

    @staticmethod
    def normalized_similarity(left: str, right: str) -> float:
        max_len = max(len(left), len(right), 1)
        return max(0.0, 1.0 - (levenshtein_distance(left, right) / max_len))
