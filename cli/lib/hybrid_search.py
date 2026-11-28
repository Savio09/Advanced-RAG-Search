from inverted_index import InvertedIndex
from .chunked_semantic_search import ChunkedSemanticSearch
from .scoring import hybrid_score, normalize, rrf_score


class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.document_map = {doc["id"]: doc for doc in documents}
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        try:
            self.idx.load()
        except FileNotFoundError:
            self.idx.build()
            self.idx.save()

    def _bm25_search(self, query: str, limit: int) -> list[dict]:
        return [
            {"id": doc_id, "score": score}
            for doc_id, score in self.idx.bm25_search(query, limit)
        ]

    def weighted_search(self, query: str, alpha: float, limit: int = 5) -> list[dict]:
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        if limit <= 0:
            return []

        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)
        combined = {}
        for results, score_name in (
            (bm25_results, "bm25_score"),
            (semantic_results, "semantic_score"),
        ):
            scores = normalize([result["score"] for result in results])
            for result, score in zip(results, scores):
                doc_id = result["id"]
                if doc_id not in combined:
                    doc = self.document_map[doc_id]
                    combined[doc_id] = {
                        "id": doc_id,
                        "title": doc["title"],
                        "description": doc["description"],
                        "bm25_score": 0.0,
                        "semantic_score": 0.0,
                    }
                combined[doc_id][score_name] = score

        for result in combined.values():
            result["hybrid_score"] = hybrid_score(
                result["bm25_score"], result["semantic_score"], alpha
            )
        return sorted(combined.values(), key=lambda result: result["hybrid_score"], reverse=True)

    def rrf_search(self, query: str, k: int = 60, limit: int = 10) -> list[dict]:
        if k < 0:
            raise ValueError("k must be non-negative")
        if limit <= 0:
            return []

        bm25_results = self._bm25_search(query, limit * 500)
        semantic_results = self.semantic_search.search_chunks(query, limit * 500)
        combined = {}
        for results, rank_name in (
            (bm25_results, "bm25_rank"),
            (semantic_results, "semantic_rank"),
        ):
            for rank, result in enumerate(results, start=1):
                doc_id = result["id"]
                if doc_id not in combined:
                    doc = self.document_map[doc_id]
                    combined[doc_id] = {
                        "id": doc_id,
                        "title": doc["title"],
                        "description": doc["description"],
                        "bm25_rank": None,
                        "semantic_rank": None,
                        "rrf_score": 0.0,
                    }
                combined[doc_id][rank_name] = rank
                combined[doc_id]["rrf_score"] += rrf_score(rank, k)

        return sorted(combined.values(), key=lambda result: result["rrf_score"], reverse=True)
