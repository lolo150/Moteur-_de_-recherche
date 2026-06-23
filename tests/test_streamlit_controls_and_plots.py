import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.app.components.plots import plot_percentage_by_query_tf, plot_score_by_query_tf
from src.data.loader import count_csv_data_rows


class DatasetControlTests(unittest.TestCase):
    def test_count_csv_data_rows_returns_rows_without_header(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.tsv"
            path.write_text("name\tvalue\nfirst\t1\nsecond\t2\nthird\t3\n", encoding="utf-8")

            self.assertEqual(count_csv_data_rows(str(path)), 3)


class PlotStyleTests(unittest.TestCase):
    def test_search_curves_do_not_show_point_markers(self):
        frame = pd.DataFrame(
            [
                {"algorithm": "BM25", "rank": 1, "query_tf": 1, "score": 0.4, "percentage": 40},
                {"algorithm": "BM25", "rank": 2, "query_tf": 2, "score": 0.6, "percentage": 60},
                {"algorithm": "TF-IDF", "rank": 1, "query_tf": 1, "score": 0.5, "percentage": 50},
            ]
        )

        for figure in [plot_score_by_query_tf(frame), plot_percentage_by_query_tf(frame)]:
            markers = [line.get_marker() for line in figure.axes[0].lines]
            self.assertTrue(markers)
            self.assertTrue(all(marker in ("", "None", None) for marker in markers))


if __name__ == "__main__":
    unittest.main()
