from __future__ import annotations

from statistics import mean

from src.core.models import SuggestionResult
from src.correction.levenshtein import levenshtein_distance
from src.correction.ngram_corrector import ngram_similarity


def overlap_at_k(left: list[int] | list[str], right: list[int] | list[str], k: int) -> float:
    if k <= 0:
        return 0.0
    left_set = set(left[:k])
    right_set = set(right[:k])
    if not left_set and not right_set:
        return 0.0
    return len(left_set & right_set) / k


def relative_mrr(reference: list[int] | list[str], compared: list[int] | list[str]) -> float:
    if not reference or not compared:
        return 0.0
    target = reference[0]
    for rank, item in enumerate(compared, start=1):
        if item == target:
            return 1 / rank
    return 0.0


def aligned_average_distance(left: list[str], right: list[str]) -> float:
    size = min(len(left), len(right))
    if size == 0:
        return 0.0
    return mean(levenshtein_distance(left[index], right[index]) for index in range(size))


def aligned_average_similarity(left: list[str], right: list[str], n: int = 3) -> float:
    size = min(len(left), len(right))
    if size == 0:
        return 0.0
    return mean(ngram_similarity(left[index], right[index], n=n) for index in range(size))


def suggestion_strings(results: list[SuggestionResult]) -> list[str]:
    return [result.suggestion for result in results]
