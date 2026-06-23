from __future__ import annotations

from itertools import combinations
from typing import Any

from src.algorithms.base import SearchAlgorithm
from src.core.config import SearchConfig
from src.core.models import SearchComparisonResult, SearchResult, SuggestionComparisonResult
from src.correction.base import SuggestionAlgorithm
from src.comparison.metrics import (
    aligned_average_distance,
    aligned_average_similarity,
    overlap_at_k,
    relative_mrr,
    suggestion_strings,
)


class AlgorithmComparisonService:
    """Compare any compatible selection of search or suggestion algorithms."""

    def compare_search_algorithms(
        self,
        algorithms: list[SearchAlgorithm],
        query: str,
        top_k: int,
        config: SearchConfig | None = None,
        allowed_doc_ids: set[int] | None = None,
    ) -> SearchComparisonResult:
        results_by_algorithm = {
            algorithm.algorithm_name: algorithm.rank(query, top_k, allowed_doc_ids=allowed_doc_ids)
            for algorithm in algorithms
        }
        return self.build_search_comparison(results_by_algorithm, top_k)

    def build_search_comparison(
        self,
        results_by_algorithm: dict[str, list[SearchResult]],
        top_k: int,
    ) -> SearchComparisonResult:
        global_rows: list[dict[str, Any]] = []
        for algorithm_name, results in results_by_algorithm.items():
            top_document = results[0].product_name if results else ""
            for result in results:
                row: dict[str, Any] = {
                    "algorithm": algorithm_name,
                    "rank": result.rank,
                    "doc_id": result.doc_id,
                    "document": result.product_name,
                    "score": result.score,
                    "percentage": result.percentage,
                    "query_tf": result.query_tf,
                    "execution_time_ms": result.execution_time_ms,
                    "returned_documents": len(results),
                    "top_document": top_document,
                    "query_used": result.query_used,
                }
                row.update(result.details)
                global_rows.append(row)

        pairwise_metrics = []
        for left_name, right_name in combinations(results_by_algorithm, 2):
            left_docs = [result.doc_id for result in results_by_algorithm[left_name]]
            right_docs = [result.doc_id for result in results_by_algorithm[right_name]]
            pairwise_metrics.append(
                {
                    "comparison": f"{left_name} vs {right_name}",
                    "left": left_name,
                    "right": right_name,
                    "overlap_at_k": round(overlap_at_k(left_docs, right_docs, top_k), 4),
                    "same_top1": bool(left_docs and right_docs and left_docs[0] == right_docs[0]),
                    "mrr_left_to_right": round(relative_mrr(left_docs, right_docs), 4),
                    "mrr_right_to_left": round(relative_mrr(right_docs, left_docs), 4),
                }
            )

        return SearchComparisonResult(results_by_algorithm, global_rows, pairwise_metrics)

    def compare_suggestion_algorithms(
        self,
        algorithms: list[SuggestionAlgorithm],
        query: str,
        top_k: int,
    ) -> SuggestionComparisonResult:
        suggestions_by_algorithm = {
            algorithm.method_name: algorithm.suggest(query, top_k)
            for algorithm in algorithms
        }
        pairwise_metrics = []
        for left_name, right_name in combinations(suggestions_by_algorithm, 2):
            left = suggestion_strings(suggestions_by_algorithm[left_name])
            right = suggestion_strings(suggestions_by_algorithm[right_name])
            pairwise_metrics.append(
                {
                    "comparison": f"{left_name} vs {right_name}",
                    "left": left_name,
                    "right": right_name,
                    "overlap_at_k": round(overlap_at_k(left, right, top_k), 4),
                    "same_top1": bool(left and right and left[0] == right[0]),
                    "average_distance": round(aligned_average_distance(left, right), 4),
                    "average_similarity": round(aligned_average_similarity(left, right), 4),
                    "mrr_left_to_right": round(relative_mrr(left, right), 4),
                    "mrr_right_to_left": round(relative_mrr(right, left), 4),
                }
            )
        return SuggestionComparisonResult(suggestions_by_algorithm, pairwise_metrics)
