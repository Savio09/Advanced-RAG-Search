import argparse

from lib.semantic_search import (
    verify_model,
    embed_text,
    verify_embeddings,
    embed_query_text,
    semantic_search,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("verify", help="Verify the model loads appropriately")
    subparsers.add_parser("verify-embeddings", help="Verify the movie embeddings")

    embed_text_parser = subparsers.add_parser(
        "embed-text", help="Create a text embedding"
    )
    embed_text_parser.add_argument("text", type=str, help="Embedding text")

    embed_query_parser = subparsers.add_parser(
        "embed-query", help="Create a query embedding"
    )
    embed_query_parser.add_argument("query", type=str, help="Search query")

    chunker = subparsers.add_parser("chunk", help="Create chunks for the data")
    chunker.add_argument("text", type=str, help="Text to chunk")
    chunker.add_argument(
        "--chunk-size", type=int, default=200, help="Number of words per chunk"
    )
    chunker.add_argument(
        "--overlap", type=int, default=0, help="Number of words shared between chunks"
    )

    search_parser = subparsers.add_parser("search", help="Search movies by meaning")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument(
        "--limit", type=int, default=5, help="Number of results to return"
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
        case "search":
            semantic_search(args.query, args.limit)
        case "chunk":
            if args.chunk_size <= 0:
                chunker.error("--chunk-size must be greater than zero")
            if not 0 <= args.overlap < args.chunk_size:
                chunker.error("--overlap must be non-negative and less than --chunk-size")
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
