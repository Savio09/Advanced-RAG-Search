import argparse

from lib.chunked_semantic_search import ChunkedSemanticSearch
from parse_json import load_movies
from lib.semantic_search import (
    verify_model,
    embed_text,
    verify_embeddings,
    embed_query_text,
    semantic_search,
    semantic_chunk_text,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("verify", help="Verify the model loads appropriately")
    subparsers.add_parser("verify-embeddings", help="Verify the movie embeddings")
    subparsers.add_parser("embed-chunks", help="Create embeddings for movie description chunks")

    embed_text_parser = subparsers.add_parser(
        "embed-text", help="Create a text embedding"
    )
    embed_text_parser.add_argument("text", type=str, help="Embedding text")

    embed_query_parser = subparsers.add_parser(
        "embed-query", help="Create a query embedding"
    )
    embed_query_parser.add_argument("query", type=str, help="Search query")

    search_parser = subparsers.add_parser("search", help="Search movies by meaning")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument(
        "--limit", type=int, default=5, help="Number of results to return"
    )

    search_chunked_parser = subparsers.add_parser(
        "search-chunked", help="Search movies using their best matching chunk"
    )
    search_chunked_parser.add_argument("query", type=str, help="Search query")
    search_chunked_parser.add_argument(
        "--limit", type=int, default=5, help="Number of results to return"
    )

    chunker = subparsers.add_parser("chunk", help="Create chunks for the data")
    chunker.add_argument("text", type=str, help="Text to chunk")
    chunker.add_argument(
        "--chunk-size", type=int, default=200, help="Number of words per chunk"
    )
    chunker.add_argument(
        "--overlap", type=int, default=0, help="Number of words shared between chunks"
    )

    semantic_chunk = subparsers.add_parser("semantic-chunk", help="Create semantic chunks")
    semantic_chunk.add_argument("text", type=str, help="Text to chunk")
    semantic_chunk.add_argument(
        "--max-chunk-size", type=int, default=4, help="Maximum number of sentences per chunk"
    )
    semantic_chunk.add_argument(
        "--overlap", type=int, default=0, help="Number of sentences shared between chunks"
    )
    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed-text":
            embed_text(args.text)
        case "embed-query":
            embed_query_text(args.query)
        case "verify-embeddings":
            verify_embeddings()
        case "embed-chunks":
            documents = load_movies("data/movies.json")
            search_engine = ChunkedSemanticSearch()
            embeddings = search_engine.load_or_create_chunk_embeddings(documents)
            print(f"Generated {len(embeddings)} chunked embeddings")
        case "search":
            semantic_search(args.query, args.limit)
        case "search-chunked":
            documents = load_movies("data/movies.json")
            search_engine = ChunkedSemanticSearch()
            search_engine.load_or_create_chunk_embeddings(documents)
            results = search_engine.search_chunks(args.query, args.limit)
            for i, result in enumerate(results, start=1):
                print(f"\n{i}. {result['title']} (score: {result['score']:.4f})")
                print(f"   {result['document']}...")
        case "semantic-chunk":
            try:
                chunks = semantic_chunk_text(args.text, args.max_chunk_size, args.overlap)
            except ValueError as error:
                semantic_chunk.error(str(error))
            print(f"Semantically chunking {len(args.text)} characters")
            for index, chunk in enumerate(chunks, start=1):
                print(f"{index}. {chunk}")
        case "chunk":
            if args.chunk_size <= 0:
                chunker.error("--chunk-size must be greater than zero")
            if not 0 <= args.overlap < args.chunk_size:
                chunker.error(
                    "--overlap must be non-negative and less than --chunk-size"
                )
            words = args.text.split()
            print(f"Chunking {len(args.text)} characters")
            step = args.chunk_size - args.overlap
            for index, start in enumerate(range(0, len(words), step), start=1):
                chunk = " ".join(words[start : start + args.chunk_size])
                print(f"{index}. {chunk}")
                if start + args.chunk_size >= len(words):
                    break
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
