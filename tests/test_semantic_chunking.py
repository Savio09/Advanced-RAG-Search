import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cli"))

from lib.semantic_search import semantic_chunk_text
import semantic_search_cli as cli


class SemanticChunkingTests(unittest.TestCase):
    def test_edge_cases_through_helper_and_cli(self):
        cases = [
            (" Leading and trailing spaces. ", ["Leading and trailing spaces."]),
            ("Text without punctuation", ["Text without punctuation"]),
            (" ", []),
            ("", []),
            ("\t\n  ", []),
            ("  No punctuation\nwith internal whitespace  ", ["No punctuation\nwith internal whitespace"]),
            ("  First!\n\tSecond?  Third.  ", ["First! Second? Third."]),
            ("First. Last sentence without punctuation  ", ["First. Last sentence without punctuation"]),
        ]
        for text, expected_chunks in cases:
            with self.subTest(text=text):
                self.assertEqual(semantic_chunk_text(text), expected_chunks)
                output = io.StringIO()
                with (
                    patch.object(sys, "argv", ["cli", "semantic-chunk", text]),
                    contextlib.redirect_stdout(output),
                ):
                    cli.main()
                expected_output = f"Semantically chunking {len(text)} characters\n"
                expected_output += "".join(
                    f"{i}. {chunk}\n" for i, chunk in enumerate(expected_chunks, start=1)
                )
                self.assertEqual(output.getvalue(), expected_output)

    def test_trimmed_sentences_preserve_overlap_without_empty_chunks(self):
        text = " \n First.  Second!\tThird?\nFourth.  "
        self.assertEqual(
            semantic_chunk_text(text, max_chunk_size=2, overlap=1),
            ["First. Second!", "Second! Third?", "Third? Fourth."],
        )


if __name__ == "__main__":
    unittest.main()
