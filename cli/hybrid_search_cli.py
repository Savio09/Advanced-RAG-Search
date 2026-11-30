import argparse

from lib.scoring import normalize


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    normalize_parser = subparsers.add_parser("normalize", help="Normalize your scores")
    normalize_parser.add_argument("scores", nargs="*", type=float, help="Scores to normalize")

    weighted_parser = subparsers.add_parser("weighted-search", help="Search with weighted keyword and semantic scores")
    weighted_parser.add_argument("query", type=str, help="Search query")
    weighted_parser.add_argument("--alpha", type=float, default=0.5, help="BM25 weight between 0 and 1")
    weighted_parser.add_argument("--limit", type=int, default=5, help="Number of results to return")

    rrf_parser = subparsers.add_parser("rrf-search", help="Search using reciprocal rank fusion")
    rrf_parser.add_argument("query", type=str, help="Search query")
    rrf_parser.add_argument("-k", type=int, default=60, help="Non-negative rank smoothing constant")
    rrf_parser.add_argument("--limit", type=int, default=5, help="Number of results to return")
    rrf_parser.add_argument(
        "--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Query enhancement method"
    )
    rrf_parser.add_argument(
        "--rerank-method", type=str, choices=["individual"], help="LLM re-ranking method"
    )

    args = parser.parse_args()

    match args.command:
        case "normalize":
            for score in normalize(args.scores):
                print(f"* {score:.4f}")
        case "weighted-search":
            if not 0 <= args.alpha <= 1:
                weighted_parser.error("--alpha must be between 0 and 1")
            if args.limit < 0:
                weighted_parser.error("--limit must be non-negative")
            if args.limit == 0:
                return
            from lib.hybrid_search import HybridSearch
            from parse_json import load_movies

            search = HybridSearch(load_movies("data/movies.json"))
            results = search.weighted_search(args.query, args.alpha, args.limit)
            for i, result in enumerate(results[:args.limit], start=1):
                print(f"{i}. {result['title']}")
                print(f"  Hybrid Score: {result['hybrid_score']:.3f}")
                print(f"  BM25: {result['bm25_score']:.3f}, Semantic: {result['semantic_score']:.3f}")
                print(f"  {result['description'][:100]}...")
        case "rrf-search":
            if args.k < 0:
                rrf_parser.error("-k must be non-negative")
            if args.limit < 0:
                rrf_parser.error("--limit must be non-negative")
            if args.limit == 0:
                return
            from lib.hybrid_search import HybridSearch
            from parse_json import load_movies

            query = args.query
            if args.enhance:
                from lib.query_enhancement import correct_spelling, rewrite_query, expand_query

                if args.enhance == "spell":
                    query = correct_spelling(query)
                elif args.enhance == "rewrite":
                    query = rewrite_query(query)
                else:
                    query = expand_query(query)
                print(f"Enhanced query ({args.enhance}): '{args.query}' -> '{query}'\n")
            search = HybridSearch(load_movies("data/movies.json"))
            candidate_limit = args.limit * 5 if args.rerank_method else args.limit
            results = search.rrf_search(query, args.k, candidate_limit)
            if args.rerank_method == "individual":
                from lib.reranking import rerank_individual

                candidates = results[:candidate_limit]
                print(f"Re-ranking top {len(candidates)} results using individual method...", flush=True)
                results = rerank_individual(query, candidates)
                print(f"Reciprocal Rank Fusion Results for '{query}' (k={args.k}):\n")
            indent = "   " if args.rerank_method else "  "
            for i, result in enumerate(results[:args.limit], start=1):
                if i > 1:
                    print()
                print(f"{i}. {result['title']}")
                if args.rerank_method:
                    print(f"{indent}Re-rank Score: {result['rerank_score']:.3f}/10")
                print(f"{indent}RRF Score: {result['rrf_score']:.3f}")
                bm25_rank = result["bm25_rank"] if result["bm25_rank"] is not None else "N/A"
                semantic_rank = result["semantic_rank"] if result["semantic_rank"] is not None else "N/A"
                print(f"{indent}BM25 Rank: {bm25_rank}, Semantic Rank: {semantic_rank}")
                print(f"{indent}{result['description'][:100]}...")
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()
