import unittest

from src.algorithms.bm25 import BM25Search
from src.algorithms.boolean import BooleanFilter
from src.algorithms.jaccard import JaccardSearch
from src.algorithms.ngram import NGramSearch
from src.algorithms.tfidf import TfidfSearch
from src.core.config import BM25Config, NGramConfig, PreprocessingConfig
from src.core.preprocessing import TextPreprocessor


CORPUS = [
    "slow cooker stainless steel",
    "coffee table solid wood",
    "slow coffee grinder",
]


class TextPreprocessorTests(unittest.TestCase):
    def test_stemming_and_lemmatization_change_tokens_when_enabled(self):
        plain = TextPreprocessor(PreprocessingConfig()).tokens("running boxes")
        processed = TextPreprocessor(
            PreprocessingConfig(use_stemming=True, use_lemmatization=True)
        ).tokens("running boxes")

        self.assertEqual(plain, ["running", "boxes"])
        self.assertEqual(processed, ["run", "box"])


class BooleanFilterTests(unittest.TestCase):
    def test_filters_with_none_and_or_semantics(self):
        preprocessor = TextPreprocessor(PreprocessingConfig())
        boolean_filter = BooleanFilter(preprocessor).fit(CORPUS)

        self.assertEqual(boolean_filter.filter("slow coffee", "NONE"), {0, 1, 2})
        self.assertEqual(boolean_filter.filter("slow coffee", "AND"), {2})
        self.assertEqual(boolean_filter.filter("slow coffee", "OR"), {0, 1, 2})


class SearchAlgorithmTests(unittest.TestCase):
    def test_bm25_ranks_matching_documents_and_keeps_metadata(self):
        algorithm = BM25Search(BM25Config(), TextPreprocessor()).fit(
            CORPUS,
            product_names=["Cooker", "Table", "Grinder"],
        )

        results = algorithm.rank("slow cooker", top_k=2)

        self.assertEqual(results[0].product_name, "Cooker")
        self.assertEqual(results[0].rank, 1)
        self.assertGreater(results[0].score, 0)
        self.assertEqual(results[0].query_tf, 2)
        self.assertEqual(results[0].query_used, "slow cooker")

    def test_tfidf_and_jaccard_share_rank_contract(self):
        tfidf_results = TfidfSearch(TextPreprocessor()).fit(CORPUS).rank("coffee", 2)
        jaccard_results = JaccardSearch(TextPreprocessor()).fit(CORPUS).rank("coffee", 2)

        self.assertEqual(len(tfidf_results), 2)
        self.assertEqual(len(jaccard_results), 2)
        self.assertTrue(all(result.percentage > 0 for result in tfidf_results))
        self.assertTrue(all(result.percentage > 0 for result in jaccard_results))

    def test_boolean_filter_limits_search_ranking(self):
        algorithm = BM25Search(BM25Config(), TextPreprocessor()).fit(CORPUS)
        allowed = BooleanFilter(TextPreprocessor()).fit(CORPUS).filter("slow coffee", "AND")

        results = algorithm.rank("slow coffee", top_k=5, allowed_doc_ids=allowed)

        self.assertEqual([result.doc_id for result in results], [2])

    def test_ngram_search_supports_word_and_char_modes(self):
        word_results = NGramSearch(
            NGramConfig(n=2, mode="word", include_unigrams=True),
            TextPreprocessor(),
        ).fit(CORPUS).rank("slow cooker", 2)
        char_results = NGramSearch(
            NGramConfig(n=3, mode="char", include_unigrams=True),
            TextPreprocessor(),
        ).fit(CORPUS).rank("slwo", 2)

        self.assertEqual(word_results[0].doc_id, 0)
        self.assertGreater(char_results[0].score, 0)


if __name__ == "__main__":
    unittest.main()
