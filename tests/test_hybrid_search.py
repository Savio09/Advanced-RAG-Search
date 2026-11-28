import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cli"))

import hybrid_search_cli as cli
from lib import hybrid_search
from lib.scoring import normalize, rrf_score


class HybridSearchTests(unittest.TestCase):
    def setUp(self):
        self.documents = [
            {"id": i, "title": f"Movie {i}", "description": str(i) * 120}
            for i in range(1, 5)
        ]
        for name in ("InvertedIndex", "ChunkedSemanticSearch"):
            patcher = patch.object(hybrid_search, name)
            setattr(self, name, patcher.start())
            self.addCleanup(patcher.stop)
        self.engine = hybrid_search.HybridSearch(self.documents)
        self.engine.idx.bm25_search.return_value = [(1, 30), (2, 20), (3, 10)]
        self.engine.semantic_search.search_chunks.return_value = [
            {"id": 4, "score": 0.8}, {"id": 2, "score": 0.6}, {"id": 1, "score": 0.4},
        ]

    def test_combines_independently_normalized_scores_by_id(self):
        results = self.engine.weighted_search("query", 0.75, 2)
        self.engine.idx.bm25_search.assert_called_once_with("query", 1000)
        self.engine.semantic_search.search_chunks.assert_called_once_with("query", 1000)
        self.assertEqual([result["id"] for result in results], [1, 2, 4, 3])
        for result, expected in zip(results, [(1, 0, .75), (.5, .5, .5), (0, 1, .25), (0, 0, 0)]):
            for key, score in zip(("bm25_score", "semantic_score", "hybrid_score"), expected):
                self.assertAlmostEqual(result[key], score)
            self.assertEqual(result["description"], str(result["id"]) * 120)

    def test_alpha_endpoints_select_each_ranking(self):
        self.assertEqual(self.engine.weighted_search("query", 1)[0]["id"], 1)
        self.assertEqual(self.engine.weighted_search("query", 0)[0]["id"], 4)

    def test_empty_and_equal_score_sets(self):
        self.engine.idx.bm25_search.return_value = []
        self.engine.semantic_search.search_chunks.return_value = [
            {"id": 1, "score": -0.2}, {"id": 2, "score": -0.2},
        ]
        results = self.engine.weighted_search("query", .5)
        self.assertEqual([result["hybrid_score"] for result in results], [.5, .5])
        self.engine.semantic_search.search_chunks.return_value = []
        self.assertEqual(self.engine.weighted_search("query", .5), [])
        self.engine.idx.bm25_search.return_value = [(1, 5), (2, 5)]
        self.assertEqual([r["hybrid_score"] for r in self.engine.weighted_search("query", .5)], [.5, .5])

    def test_invalid_alpha_and_zero_limit(self):
        for alpha in (-.1, 1.1, float("nan")):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                self.engine.weighted_search("query", alpha)
        self.assertEqual(self.engine.weighted_search("query", .5, 0), [])
        self.engine.idx.bm25_search.assert_not_called()
        self.engine.semantic_search.search_chunks.assert_not_called()

    def test_initialization_loads_or_rebuilds_keyword_index(self):
        self.engine.idx.load.assert_called_once()
        self.engine.idx.build.assert_not_called()
        self.engine.semantic_search.load_or_create_chunk_embeddings.assert_called_once_with(self.documents)
        self.InvertedIndex.return_value.load.side_effect = FileNotFoundError
        hybrid_search.HybridSearch(self.documents)
        self.engine.idx.build.assert_called_once()
        self.engine.idx.save.assert_called_once()

    def test_cli_defaults_custom_options_and_result_limit(self):
        for options, alpha, limit in (([], .5, 5), (["--alpha", ".75", "--limit", "1"], .75, 1)):
            with self.subTest(options=options):
                results = [
                    {"title": "Movie", "description": "x" * 120, "hybrid_score": .75, "bm25_score": 1., "semantic_score": 0.},
                ] * 6
                output = io.StringIO()
                with (
                    patch.object(sys, "argv", ["cli", "weighted-search", "query", *options]),
                    patch.object(hybrid_search, "HybridSearch") as search_class,
                    patch("parse_json.load_movies", return_value=self.documents),
                    contextlib.redirect_stdout(output),
                ):
                    search_class.return_value.weighted_search.return_value = results
                    cli.main()
                search_class.assert_called_once_with(self.documents)
                search_class.return_value.weighted_search.assert_called_once_with("query", alpha, limit)
                expected = "".join(
                    f"{i}. Movie\n  Hybrid Score: 0.750\n  BM25: 1.000, Semantic: 0.000\n  {'x' * 100}...\n"
                    for i in range(1, limit + 1)
                )
                self.assertEqual(output.getvalue(), expected)

    def test_rrf_sums_ranks_and_preserves_single_source_results(self):
        results = self.engine.rrf_search("query", 60, 2)
        self.engine.idx.bm25_search.assert_called_once_with("query", 1000)
        self.engine.semantic_search.search_chunks.assert_called_once_with("query", 1000)
        self.assertEqual([result["id"] for result in results], [1, 2, 4, 3])
        expected = [
            (1, 3, 1 / 61 + 1 / 63),
            (2, 2, 2 / 62),
            (None, 1, 1 / 61),
            (3, None, 1 / 63),
        ]
        for result, (bm25_rank, semantic_rank, score) in zip(results, expected):
            self.assertEqual(result["bm25_rank"], bm25_rank)
            self.assertEqual(result["semantic_rank"], semantic_rank)
            self.assertAlmostEqual(result["rrf_score"], score)
            self.assertEqual(result["description"], str(result["id"]) * 120)

    def test_rrf_uses_order_not_raw_scores_and_supports_zero_k(self):
        expected = self.engine.rrf_search("query", 0)
        self.assertAlmostEqual(expected[0]["rrf_score"], 1 + 1 / 3)
        self.engine.idx.bm25_search.return_value = [(1, -10), (2, -10), (3, -10)]
        for result in self.engine.semantic_search.search_chunks.return_value:
            result["score"] = 10000
        self.assertEqual(self.engine.rrf_search("query", 0), expected)
        self.assertAlmostEqual(rrf_score(1), 1 / 61)

    def test_rrf_empty_sources_and_invalid_options(self):
        with self.assertRaises(ValueError):
            self.engine.rrf_search("query", -1)
        self.assertEqual(self.engine.rrf_search("query", 60, 0), [])
        self.engine.idx.bm25_search.assert_not_called()
        self.engine.semantic_search.search_chunks.assert_not_called()
        self.engine.idx.bm25_search.return_value = []
        results = self.engine.rrf_search("query")
        self.assertEqual([result["id"] for result in results], [4, 2, 1])
        self.assertTrue(all(result["bm25_rank"] is None for result in results))
        self.engine.semantic_search.search_chunks.return_value = []
        self.assertEqual(self.engine.rrf_search("query"), [])
        self.engine.idx.bm25_search.return_value = [(2, 10)]
        result = self.engine.rrf_search("query")[0]
        self.assertIsNone(result["semantic_rank"])
        self.assertAlmostEqual(result["rrf_score"], 1 / 61)

    def test_rrf_cli_defaults_custom_options_and_format(self):
        for options, k, limit in (([], 60, 5), (["-k", "0", "--limit", "1"], 0, 1)):
            with self.subTest(options=options):
                output = io.StringIO()
                with (
                    patch.object(sys, "argv", ["cli", "rrf-search", "query", *options]),
                    patch.object(hybrid_search, "HybridSearch") as search_class,
                    patch("parse_json.load_movies", return_value=self.documents),
                    contextlib.redirect_stdout(output),
                ):
                    search_class.return_value.rrf_search.return_value = [
                        {"title": "Movie", "description": "x" * 120, "rrf_score": 2 / 61,
                         "bm25_rank": 1, "semantic_rank": 1},
                        {"title": "Other", "description": "Short", "rrf_score": 1 / 62,
                         "bm25_rank": None, "semantic_rank": 2},
                    ]
                    cli.main()
                search_class.assert_called_once_with(self.documents)
                search_class.return_value.rrf_search.assert_called_once_with("query", k, limit)
                expected = f"1. Movie\n  RRF Score: 0.033\n  BM25 Rank: 1, Semantic Rank: 1\n  {'x' * 100}...\n"
                if limit > 1:
                    expected += "\n2. Other\n  RRF Score: 0.016\n  BM25 Rank: N/A, Semantic Rank: 2\n  Short...\n"
                self.assertEqual(output.getvalue(), expected)

    def test_rrf_cli_rejects_missing_query_and_invalid_parameters(self):
        for args in ([], ["query", "-k", "bad"], ["query", "-k", "-1"], ["query", "--limit", "-1"]):
            with (
                self.subTest(args=args),
                patch.object(sys, "argv", ["cli", "rrf-search", *args]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                cli.main()
            self.assertEqual(error.exception.code, 2)

    def test_normalize_command_still_works(self):
        self.assertEqual(normalize([]), [])
        self.assertEqual(normalize([2, 2]), [1., 1.])
        self.assertEqual(normalize([-2, 0, 2]), [0., .5, 1.])
        output = io.StringIO()
        with patch.object(sys, "argv", ["cli", "normalize", "10", "20", "30"]), contextlib.redirect_stdout(output):
            cli.main()
        self.assertEqual(output.getvalue(), "* 0.0000\n* 0.5000\n* 1.0000\n")


if __name__ == "__main__":
    unittest.main()
