import unittest

from src.comparison.comparison_service import AlgorithmComparisonService
from src.correction.hybrid_ngram_levenshtein import NGramLevenshteinCorrector
from src.correction.levenshtein import LevenshteinCorrector, levenshtein_distance
from src.correction.ngram_corrector import NGramCorrector


CORPUS = [
    "slow cooker stainless steel",
    "coffee table solid wood",
    "dishwasher safe plate",
]


class CorrectionTests(unittest.TestCase):
    def test_levenshtein_distance_and_similarity(self):
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)
        self.assertAlmostEqual(
            LevenshteinCorrector.normalized_similarity("kitten", "sitting"),
            1 - (3 / 7),
        )

    def test_correctors_return_structured_suggestions(self):
        levenshtein = LevenshteinCorrector(max_distance=2).fit(CORPUS)
        ngram = NGramCorrector(n=3).fit(CORPUS)
        hybrid = NGramLevenshteinCorrector(n=3, max_distance=2).fit(CORPUS)

        self.assertEqual(levenshtein.correct_query("slwo cooker"), "slow cooker")
        self.assertEqual(hybrid.correct_query("slwo cooker"), "slow cooker")
        self.assertEqual(ngram.suggest("cofee", limit=1)[0].suggestion, "coffee")
        self.assertEqual(hybrid.suggest("slwo", limit=1)[0].method, "NGram + Levenshtein")


class ComparisonServiceTests(unittest.TestCase):
    def test_compare_suggestion_algorithms_reports_pairwise_metrics(self):
        service = AlgorithmComparisonService()
        algorithms = [
            LevenshteinCorrector(max_distance=2).fit(CORPUS),
            NGramCorrector(n=3).fit(CORPUS),
            NGramLevenshteinCorrector(n=3, max_distance=2).fit(CORPUS),
        ]

        result = service.compare_suggestion_algorithms(algorithms, "slwo", top_k=3)

        self.assertEqual(set(result.suggestions_by_algorithm), {
            "Levenshtein",
            "NGram",
            "NGram + Levenshtein",
        })
        self.assertTrue(result.pairwise_metrics)
        self.assertIn("overlap_at_k", result.pairwise_metrics[0])


if __name__ == "__main__":
    unittest.main()
