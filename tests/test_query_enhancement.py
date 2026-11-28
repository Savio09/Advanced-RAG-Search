import contextlib
import io
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cli"))

import hybrid_search_cli as cli
from lib import hybrid_search, query_enhancement


class QueryEnhancementTests(unittest.TestCase):
    def setUp(self):
        for patcher in (
            patch.object(query_enhancement, "load_dotenv"),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.object(query_enhancement, "OpenAI")
        self.client_class = patcher.start()
        self.addCleanup(patcher.stop)
        self.create = self.client_class.return_value.__enter__.return_value.chat.completions.create

    def respond_with(self, content):
        self.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
        )

    def test_corrects_spelling_using_configured_model_and_prompt(self):
        self.respond_with("  a bear in London\n")
        self.assertEqual(query_enhancement.correct_spelling("a baer in London"), "a bear in London")
        self.client_class.assert_called_once_with(base_url="https://openrouter.ai/api/v1", api_key="test-key")
        kwargs = self.create.call_args.kwargs
        self.assertEqual(kwargs["model"], "openrouter/free")
        self.assertEqual(len(kwargs["messages"]), 1)
        prompt = kwargs["messages"][0]["content"]
        self.assertIn('User query: "a baer in London"', prompt)
        self.assertIn("Do not rewrite, add, remove, or reorder words.", prompt)

    def test_unchanged_query_and_empty_responses(self):
        for content in ("Paddington!", None, "", " \n"):
            with self.subTest(content=content):
                self.respond_with(content)
                self.assertEqual(query_enhancement.correct_spelling("Paddington!"), "Paddington!")

    def test_blank_input_and_missing_key_do_not_call_model(self):
        self.assertEqual(query_enhancement.correct_spelling(" \t"), " \t")
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENROUTER_API_KEY"):
                query_enhancement.correct_spelling("query")
        self.client_class.assert_not_called()

    def test_cli_enhances_only_when_requested(self):
        for options, expected_query in (([], "a baer"), (["--enhance", "spell"], "a bear")):
            with self.subTest(options=options):
                output = io.StringIO()
                with (
                    patch.object(sys, "argv", ["cli", "rrf-search", "a baer", "-k", "20", "--limit", "1", *options]),
                    patch.object(query_enhancement, "correct_spelling", return_value="a bear") as correct,
                    patch.object(hybrid_search, "HybridSearch") as search_class,
                    patch("parse_json.load_movies", return_value=[]),
                    contextlib.redirect_stdout(output),
                ):
                    search_class.return_value.rrf_search.return_value = [
                        {"title": "Paddington", "rrf_score": .033, "bm25_rank": 1,
                         "semantic_rank": 1, "description": "A bear in London."},
                    ]
                    cli.main()
                search_class.return_value.rrf_search.assert_called_once_with(expected_query, 20, 1)
                expected = "1. Paddington\n  RRF Score: 0.033\n  BM25 Rank: 1, Semantic Rank: 1\n  A bear in London....\n"
                if options:
                    correct.assert_called_once_with("a baer")
                    expected = "Enhanced query (spell): 'a baer' -> 'a bear'\n\n" + expected
                else:
                    correct.assert_not_called()
                self.assertEqual(output.getvalue(), expected)
        self.client_class.assert_not_called()

    def test_cli_rejects_unknown_enhancement(self):
        with (
            patch.object(sys, "argv", ["cli", "rrf-search", "query", "--enhance", "unknown"]),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            cli.main()
        self.assertEqual(error.exception.code, 2)
        self.client_class.assert_not_called()


if __name__ == "__main__":
    unittest.main()
