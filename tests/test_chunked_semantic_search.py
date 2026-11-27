import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cli"))

from lib import chunked_semantic_search as chunked
import semantic_search_cli as cli


class ChunkedSemanticSearchTests(unittest.TestCase):
    def setUp(self):
        temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(temporary_directory.cleanup)
        cache = Path(temporary_directory.name) / "cache"
        self.embeddings_path = cache / "chunk_embeddings.npy"
        self.metadata_path = cache / "chunk_metadata.json"
        for name, path in (
            ("CHUNK_EMBEDDINGS_PATH", self.embeddings_path),
            ("CHUNK_METADATA_PATH", self.metadata_path),
        ):
            patcher = patch.object(chunked, name, path)
            patcher.start()
            self.addCleanup(patcher.stop)
        model_patcher = patch("lib.semantic_search.SentenceTransformer")
        self.model_class = model_patcher.start()
        self.addCleanup(model_patcher.stop)
        self.model = self.model_class.return_value
        self.model.encode.side_effect = lambda texts, **kwargs: np.arange(
            len(texts) * 3, dtype=np.float32
        ).reshape(len(texts), 3)
        self.documents = [
            {"id": 20, "title": "Empty", "description": ""},
            {"id": 10, "title": "Long", "description": "One. Two! Three? Four. Five."},
            {"id": 30, "title": "Blank", "description": " \t\n"},
            {"id": 40, "title": "Short", "description": "Last sentence."},
        ]

    def test_model_name_and_initial_state(self):
        engine = chunked.ChunkedSemanticSearch("custom-model")
        self.model_class.assert_called_once_with("custom-model")
        self.assertIsNone(engine.chunk_embeddings)
        self.assertIsNone(engine.chunk_metadata)
        self.assertIsNone(engine.embeddings)

    def test_build_preserves_chunk_order_and_document_indices(self):
        engine = chunked.ChunkedSemanticSearch()
        embeddings = engine.build_chunk_embeddings(self.documents)
        self.model.encode.assert_called_once_with(
            ["One. Two! Three? Four.", "Four. Five.", "Last sentence."],
            show_progress_bar=True,
        )
        expected_metadata = [
            {"movie_idx": 1, "chunk_idx": 0, "total_chunks": 2},
            {"movie_idx": 1, "chunk_idx": 1, "total_chunks": 2},
            {"movie_idx": 3, "chunk_idx": 0, "total_chunks": 1},
        ]
        self.assertIs(engine.documents, self.documents)
        self.assertEqual(engine.document_map, {doc["id"]: doc for doc in self.documents})
        self.assertIs(embeddings, engine.chunk_embeddings)
        self.assertEqual(engine.chunk_metadata, expected_metadata)
        np.testing.assert_array_equal(np.load(self.embeddings_path), embeddings)
        self.assertEqual(
            json.loads(self.metadata_path.read_text()),
            {"chunks": expected_metadata, "total_chunks": 3},
        )

    def test_cached_embeddings_load_without_encoding(self):
        built = chunked.ChunkedSemanticSearch()
        expected = built.build_chunk_embeddings(self.documents)
        self.model.encode.reset_mock()
        loaded = chunked.ChunkedSemanticSearch()
        actual = loaded.load_or_create_chunk_embeddings(self.documents)
        self.model.encode.assert_not_called()
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(loaded.chunk_metadata, built.chunk_metadata)
        self.assertIs(loaded.documents, self.documents)
        self.assertEqual(loaded.document_map, built.document_map)

    def test_rebuilds_if_either_cache_file_is_missing(self):
        engine = chunked.ChunkedSemanticSearch()
        engine.load_or_create_chunk_embeddings(self.documents)
        for missing_path in (self.embeddings_path, self.metadata_path):
            with self.subTest(missing_file=missing_path.name):
                missing_path.unlink()
                self.model.encode.reset_mock()
                embeddings = engine.load_or_create_chunk_embeddings(self.documents)
                self.model.encode.assert_called_once()
                self.assertEqual(len(embeddings), 3)
                self.assertTrue(self.embeddings_path.exists())
                self.assertTrue(self.metadata_path.exists())

    def test_empty_descriptions_produce_no_chunks(self):
        engine = chunked.ChunkedSemanticSearch()
        for documents in ([], [self.documents[0], self.documents[2]]):
            with self.subTest(documents=documents):
                embeddings = engine.build_chunk_embeddings(documents)
                self.assertEqual(len(embeddings), 0)
                self.assertEqual(engine.chunk_metadata, [])
                self.assertEqual(
                    json.loads(self.metadata_path.read_text()),
                    {"chunks": [], "total_chunks": 0},
                )

    def test_search_ranks_movies_by_best_chunk_and_truncates_descriptions(self):
        engine = chunked.ChunkedSemanticSearch()
        engine.documents = [
            {"id": 90, "title": "Skipped", "description": ""},
            {"id": 20, "title": "Best", "description": "A" * 120},
            {"id": 10, "title": "Second", "description": "Short description"},
            {"id": 30, "title": "Negative", "description": "Opposite direction"},
        ]
        engine.chunk_embeddings = np.array([
            [0., 1.], [30., 40.], [2., 0.], [-1., 0.], [0., 1.],
        ])
        engine.chunk_metadata = [
            {"movie_idx": 1, "chunk_idx": 0},
            {"movie_idx": 2, "chunk_idx": 0},
            {"movie_idx": 1, "chunk_idx": 1},
            {"movie_idx": 3, "chunk_idx": 0},
            {"movie_idx": 1, "chunk_idx": 2},
        ]
        self.model.encode.side_effect = None
        self.model.encode.return_value = np.array([[1., 0.]])
        results = engine.search_chunks("query")
        self.model.encode.assert_called_once_with(["query"])
        self.assertEqual(results, [
            {"id": 20, "title": "Best", "document": "A" * 100, "score": 1.0},
            {"id": 10, "title": "Second", "document": "Short description", "score": 0.6},
            {"id": 30, "title": "Negative", "document": "Opposite direction", "score": -1.0},
        ])
        self.assertEqual(engine.search_chunks("query", 2), results[:2])
        self.assertEqual(engine.search_chunks("query", 0), [])
        self.assertEqual(engine.search_chunks("query", -1), [])

    def test_search_sorts_before_rounding_and_defaults_to_ten_movies(self):
        engine = chunked.ChunkedSemanticSearch()
        engine.documents = [
            {"id": i, "title": str(i), "description": "Description"}
            for i in range(12)
        ]
        scores = np.linspace(0.80001, 0.80012, 12)
        engine.chunk_embeddings = np.array([
            [score, np.sqrt(1 - score ** 2)] for score in scores
        ])
        engine.chunk_metadata = [
            {"movie_idx": i, "chunk_idx": 0} for i in range(12)
        ]
        self.model.encode.side_effect = None
        self.model.encode.return_value = np.array([[1., 0.]])
        results = engine.search_chunks("query")
        self.assertEqual([result["id"] for result in results], list(range(11, 1, -1)))
        self.assertTrue(all(result["score"] == 0.8 for result in results))

    def test_search_empty_corpus_and_invalid_queries(self):
        engine = chunked.ChunkedSemanticSearch()
        with self.assertRaisesRegex(ValueError, "No chunk embeddings loaded"):
            engine.search_chunks("query")
        engine.build_chunk_embeddings([])
        self.assertEqual(engine.search_chunks("query"), [])
        for query in ("", " \t\n"):
            with self.subTest(query=query), self.assertRaises(ValueError):
                engine.search_chunks(query)

    def test_cli_search_chunked_defaults_limit_and_output(self):
        for options, limit in (([], 5), (["--limit", "2"], 2)):
            with self.subTest(options=options):
                output = io.StringIO()
                with (
                    patch.object(sys, "argv", ["cli", "search-chunked", "space travel", *options]),
                    patch.object(cli, "load_movies", return_value=self.documents) as load_movies,
                    patch.object(cli, "ChunkedSemanticSearch") as engine_class,
                    contextlib.redirect_stdout(output),
                ):
                    engine = engine_class.return_value
                    engine.search_chunks.return_value = [
                        {"id": 10, "title": "Movie", "document": "Description", "score": 0.789},
                        {"id": 20, "title": "Another", "document": "More text", "score": 0.123},
                    ]
                    cli.main()
                load_movies.assert_called_once_with("data/movies.json")
                engine.load_or_create_chunk_embeddings.assert_called_once_with(self.documents)
                engine.search_chunks.assert_called_once_with("space travel", limit)
                self.assertEqual(
                    output.getvalue(),
                    "\n1. Movie (score: 0.7890)\n   Description...\n"
                    "\n2. Another (score: 0.1230)\n   More text...\n",
                )

    def test_cli_search_chunked_requires_query_and_integer_limit(self):
        for args in ([], ["query", "--limit", "bad"]):
            with (
                self.subTest(args=args),
                patch.object(sys, "argv", ["cli", "search-chunked", *args]),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                cli.main()
            self.assertEqual(error.exception.code, 2)

    def test_cli_builds_and_reports_chunk_count(self):
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["semantic_search_cli.py", "embed-chunks"]),
            patch.object(cli, "load_movies", return_value=self.documents) as load_movies,
            contextlib.redirect_stdout(output),
        ):
            cli.main()
        load_movies.assert_called_once_with("data/movies.json")
        self.assertEqual(output.getvalue(), "Generated 3 chunked embeddings\n")
        self.assertTrue(self.embeddings_path.exists())
        self.assertTrue(self.metadata_path.exists())


if __name__ == "__main__":
    unittest.main()
