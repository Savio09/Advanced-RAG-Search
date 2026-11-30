import contextlib
import copy
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cli"))

import hybrid_search_cli as cli
from lib import hybrid_search, query_enhancement, reranking


def response(content):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class RerankingTests(unittest.TestCase):
    def setUp(self):
        for patcher in (
            patch.object(reranking, "load_dotenv"),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        client_patcher = patch.object(reranking, "OpenAI")
        self.client_class = client_patcher.start()
        self.addCleanup(client_patcher.stop)
        self.create = self.client_class.return_value.__enter__.return_value.chat.completions.create
        sleep_patcher = patch.object(reranking.time, "sleep")
        self.sleep = sleep_patcher.start()
        self.addCleanup(sleep_patcher.stop)
        self.documents = [
            {"id": i, "title": f"Movie {i}", "description": str(i) * 120,
             "rrf_score": .03 / i, "bm25_rank": i, "semantic_rank": i + 1}
            for i in range(1, 7)
        ]

    def test_scores_each_document_and_preserves_metadata_and_tie_order(self):
        events = []
        replies = iter([response("3"), response(" 9.5\n"), response("9.5")])

        def create(**kwargs):
            events.append("request")
            return next(replies)

        self.create.side_effect = create
        self.sleep.side_effect = lambda seconds: events.append(f"sleep {seconds}")
        original = copy.deepcopy(self.documents[:3])
        results = reranking.rerank_individual("family bears", self.documents[:3])
        self.assertEqual([doc["id"] for doc in results], [2, 3, 1])
        self.assertEqual([doc["rerank_score"] for doc in results], [9.5, 9.5, 3])
        self.assertEqual(events, ["request", "sleep 3", "request", "sleep 3", "request"])
        self.assertEqual(self.documents[:3], original)
        for result in results:
            self.assertEqual({k: v for k, v in result.items() if k != "rerank_score"}, original[result["id"] - 1])
        for request, doc in zip(self.create.call_args_list, original):
            self.assertEqual(request.kwargs["model"], "openrouter/free")
            message = request.kwargs["messages"][0]
            self.assertEqual(message["role"], "system")
            self.assertIn('Query: "family bears"', message["content"])
            self.assertIn(doc["description"], message["content"])

    def test_supports_document_field_and_score_boundaries(self):
        self.create.side_effect = [response("0"), response("10")]
        results = reranking.rerank_individual("query", [
            {"title": "First", "document": "Full description"},
            {"title": "Second", "document": "Another description"},
        ])
        self.assertEqual([r["rerank_score"] for r in results], [10., 0.])
        self.assertIn("Full description", self.create.call_args_list[0].kwargs["messages"][0]["content"])

    def test_rejects_missing_nonnumeric_and_out_of_range_scores(self):
        for content in (None, "", " ", "nine", "8/10", "nan", "inf", "-1", "11"):
            with self.subTest(content=content):
                self.create.return_value = response(content)
                with self.assertRaisesRegex(ValueError, "expected a number from 0 to 10"):
                    reranking.rerank_individual("query", self.documents[:1])
        self.sleep.assert_not_called()

    def test_empty_candidates_and_missing_key_make_no_requests(self):
        self.assertEqual(reranking.rerank_individual("query", []), [])
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENROUTER_API_KEY"):
                reranking.rerank_individual("query", self.documents[:1])
        self.client_class.assert_not_called()
        self.sleep.assert_not_called()

    def test_cli_reranks_only_five_times_limit_then_truncates(self):
        self.create.side_effect = [response(str(score)) for score in [1, 2, 3, 4, 10]]
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["cli", "rrf-search", "baers", "--enhance", "spell",
                                       "--rerank-method", "individual", "--limit", "1", "-k", "20"]),
            patch.object(query_enhancement, "correct_spelling", return_value="bears"),
            patch.object(hybrid_search, "HybridSearch") as search_class,
            patch("parse_json.load_movies", return_value=[]),
            contextlib.redirect_stdout(output),
        ):
            search_class.return_value.rrf_search.return_value = self.documents
            cli.main()
        search_class.return_value.rrf_search.assert_called_once_with("bears", 20, 5)
        self.assertEqual(self.create.call_count, 5)
        self.assertEqual(self.sleep.call_args_list, [call(3)] * 4)
        for request in self.create.call_args_list:
            self.assertIn('Query: "bears"', request.kwargs["messages"][0]["content"])
        self.assertEqual(
            output.getvalue(),
            "Enhanced query (spell): 'baers' -> 'bears'\n\n"
            "Re-ranking top 5 results using individual method...\n"
            "Reciprocal Rank Fusion Results for 'bears' (k=20):\n\n"
            "1. Movie 5\n   Re-rank Score: 10.000/10\n   RRF Score: 0.006\n"
            f"   BM25 Rank: 5, Semantic Rank: 6\n   {'5' * 100}...\n",
        )

    def test_cli_without_reranking_and_zero_limit_make_no_llm_requests(self):
        for options in ([], ["--rerank-method", "individual", "--limit", "0"]):
            with (
                self.subTest(options=options),
                patch.object(sys, "argv", ["cli", "rrf-search", "query", *options]),
                patch.object(hybrid_search, "HybridSearch") as search_class,
                patch("parse_json.load_movies", return_value=[]),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                search_class.return_value.rrf_search.return_value = self.documents
                cli.main()
                if not options:
                    search_class.return_value.rrf_search.assert_called_once_with("query", 60, 5)
                else:
                    search_class.assert_not_called()
        self.client_class.assert_not_called()
        self.sleep.assert_not_called()

    def test_cli_rejects_unknown_reranking_method(self):
        with (
            patch.object(sys, "argv", ["cli", "rrf-search", "query", "--rerank-method", "unknown"]),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            cli.main()
        self.assertEqual(error.exception.code, 2)
        self.client_class.assert_not_called()


if __name__ == "__main__":
    unittest.main()
