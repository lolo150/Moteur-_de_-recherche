from __future__ import annotations

import pandas as pd

from src.core.models import SearchComparisonResult, SearchResult, SuggestionComparisonResult


def search_results_to_dataframe(results: list[SearchResult]) -> pd.DataFrame:
    rows = []
    for result in results:
        row = {
            "algorithm": result.algorithm,
            "rank": result.rank,
            "doc_id": result.doc_id,
            "document": result.product_name,
            "score": round(result.score, 6),
            "percentage": result.percentage,
            "query_tf": result.query_tf,
            "document_word_count": result.document_word_count,
            "document_char_count": result.document_char_count,
            "query_used": result.query_used,
            "execution_time_ms": round(result.execution_time_ms or 0.0, 4),
        }
        row.update(result.details)
        rows.append(row)
    return pd.DataFrame(rows)


def global_search_dataframe(comparison: SearchComparisonResult) -> pd.DataFrame:
    return pd.DataFrame(comparison.global_rows)


def pairwise_dataframe(comparison: SearchComparisonResult | SuggestionComparisonResult) -> pd.DataFrame:
    return pd.DataFrame(comparison.pairwise_metrics)


def suggestions_dataframe(comparison: SuggestionComparisonResult) -> pd.DataFrame:
    rows = []
    for method, suggestions in comparison.suggestions_by_algorithm.items():
        for suggestion in suggestions:
            rows.append(
                {
                    "method": method,
                    "rank": suggestion.rank,
                    "query": suggestion.query,
                    "suggestion": suggestion.suggestion,
                    "ngram_score": suggestion.ngram_score,
                    "ngram_similarity": suggestion.ngram_similarity,
                    "levenshtein_distance": suggestion.levenshtein_distance,
                    "levenshtein_similarity": suggestion.levenshtein_similarity,
                    "execution_time_ms": suggestion.execution_time_ms,
                }
            )
    return pd.DataFrame(rows)
