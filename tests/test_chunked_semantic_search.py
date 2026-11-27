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
