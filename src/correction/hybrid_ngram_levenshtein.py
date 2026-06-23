from __future__ import annotations

import time
from collections import Counter, defaultdict
from collections.abc import Iterable

from src.core.models import SuggestionResult
from src.core.preprocessing import char_ngrams
from src.correction.base import SuggestionAlgorithm
from src.correction.levenshtein import extract_words, levenshtein_distance
from src.correction.ngram_corrector import ngram_similarity


class NGramLevenshteinCorrector(SuggestionAlgorithm):
    """Use n-grams as a candidate prefilter, then rank by Levenshtein."""

    method_name = "NGram + Levenshtein"

    def __init__(self, n: int = 3, max_distance: int = 3, candidate_limit: int = 80):
        self.n = n
        self.max_distance = max_distance
        self.candidate_limit = candidate_limit
        self.lexicon: set[str] = set()
        self.word_frequency: Counter[str] = Counter()
        self.char_index: defaultdict[str, set[str]] = defaultdict(set)

    def fit(self, corpus: Iterable[str]) -> "NGramLevenshteinCorrector":
        for document in corpus:
            words = extract_words(document)
            self.word_frequency.update(words)
            for word in words:
                if word in self.lexicon:
                    continue
                self.lexicon.add(word)
                for gram in char_ngrams(word, self.n, include_unigrams=True):
                    self.char_index[gram].add(word)
        return self

    def suggest(self, query: str, limit: int = 5) -> list[SuggestionResult]:
        start = time.perf_counter()
        words = extract_words(query)
        if not words:
            return []
        prefix = [self.correct_word(word, limit=1)[0][0] if self.correct_word(word, limit=1) else word for word in words[:-1]]
        target = words[-1]
        candidates = self.correct_word(target, limit=limit)
        elapsed_ms = (time.perf_counter() - start) * 1000

        results = []
        for rank, (candidate, distance, gram_score) in enumerate(candidates, start=1):
            suggestion = " ".join(prefix + [candidate])
            results.append(
                SuggestionResult(
                    method=self.method_name,
                    rank=rank,
                    query=query,
                    suggestion=suggestion,
                    ngram_score=float(gram_score),
                    ngram_similarity=ngram_similarity(target, candidate, self.n),
                    levenshtein_distance=float(distance),
                    levenshtein_similarity=max(0.0, 1.0 - distance / max(len(target), len(candidate), 1)),
                    execution_time_ms=elapsed_ms,
                )
            )
        return results

    def correct_query(self, query: str) -> str:
        corrected = []
        for word in extract_words(query):
            candidates = self.correct_word(word, limit=1)
            corrected.append(candidates[0][0] if candidates else word)
        return " ".join(corrected)

    def correct_word(self, word: str, limit: int = 1) -> list[tuple[str, int, int]]:
        word = (word or "").lower().strip()
        if not word:
            return []

        scores: Counter[str] = Counter()
        for gram in char_ngrams(word, self.n, include_unigrams=True):
            for candidate in self.char_index.get(gram, set()):
                if abs(len(candidate) - len(word)) <= self.max_distance:
                    scores[candidate] += 1
        if word in self.lexicon:
            scores[word] += 1

        candidates = sorted(
            scores,
            key=lambda candidate: (
                -scores[candidate],
                -self.word_frequency[candidate],
                abs(len(candidate) - len(word)),
                candidate,
            ),
        )[: self.candidate_limit]

        results = []
        for candidate in candidates:
            distance = levenshtein_distance(word, candidate)
            if distance <= self.max_distance:
                results.append((candidate, distance, scores[candidate]))

        if not results:
            return [(word, 0, 0)] if word in self.lexicon else []

        results.sort(key=lambda item: (item[1], -item[2], -self.word_frequency[item[0]], item[0]))
        exact_frequency = self.word_frequency.get(word, 0)
        if results[0][0] == word and exact_frequency < 5:
            better = [
                item
                for item in results
                if item[0] != word
                and item[1] <= self.max_distance
                and self.word_frequency[item[0]] >= max(5, exact_frequency * 5)
            ]
            if better:
                results = better + [item for item in results if item not in better]
        return results[:limit]
