import json
from pathlib import Path

import numpy as np

from .semantic_search import SemanticSearch, cosine_similarity, semantic_chunk_text

CHUNK_EMBEDDINGS_PATH = Path("cache/chunk_embeddings.npy")
CHUNK_METADATA_PATH = Path("cache/chunk_metadata.json")


class ChunkedSemanticSearch(SemanticSearch):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        super().__init__(model_name)
        self.chunk_embeddings = None
        self.chunk_metadata = None

    def build_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {document["id"]: document for document in documents}
        all_chunks = []
        chunk_metadata = []

        for movie_idx, document in enumerate(documents):
            description = document["description"]
            if not description.strip():
                continue
            chunks = semantic_chunk_text(description, max_chunk_size=4, overlap=1)
            all_chunks.extend(chunks)
            for chunk_idx in range(len(chunks)):
                chunk_metadata.append(
                    {
                        "movie_idx": movie_idx,
                        "chunk_idx": chunk_idx,
                        "total_chunks": len(chunks),
                    }
                )

        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)
        self.chunk_metadata = chunk_metadata

        CHUNK_EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.save(CHUNK_EMBEDDINGS_PATH, self.chunk_embeddings)
        with CHUNK_METADATA_PATH.open("w", encoding="utf-8") as f:
            json.dump(
                {"chunks": chunk_metadata, "total_chunks": len(all_chunks)}, f, indent=2
            )
        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[dict]) -> np.ndarray:
        self.documents = documents
        self.document_map = {document["id"]: document for document in documents}
        if CHUNK_EMBEDDINGS_PATH.exists() and CHUNK_METADATA_PATH.exists():
            self.chunk_embeddings = np.load(CHUNK_EMBEDDINGS_PATH)
            with CHUNK_METADATA_PATH.open(encoding="utf-8") as f:
                self.chunk_metadata = json.load(f)["chunks"]
            return self.chunk_embeddings
        return self.build_chunk_embeddings(documents)

    def search_chunks(self, query: str, limit: int = 10) -> list[dict]:
        if self.chunk_embeddings is None or self.chunk_metadata is None:
            raise ValueError(
                "No chunk embeddings loaded. Call `load_or_create_chunk_embeddings` first."
            )
        query_embedding = self.generate_embedding(query)
        chunk_scores = []
        for embedding, metadata in zip(self.chunk_embeddings, self.chunk_metadata):
            chunk_scores.append(
                {
                    "chunk_idx": metadata["chunk_idx"],
                    "movie_idx": metadata["movie_idx"],
                    "score": cosine_similarity(embedding, query_embedding),
                }
            )

        movie_scores = {}
        for chunk_score in chunk_scores:
            movie_idx = chunk_score["movie_idx"]
            if (
                movie_idx not in movie_scores
                or chunk_score["score"] > movie_scores[movie_idx]["score"]
            ):
                movie_scores[movie_idx] = chunk_score

        ranked_movies = sorted(
            movie_scores.values(), key=lambda movie: movie["score"], reverse=True
        )
        results = []
        for movie_score in ranked_movies[: max(0, limit)]:
            doc = self.documents[movie_score["movie_idx"]]
            results.append(
                {
                    "id": doc["id"],
                    "title": doc["title"],
                    "document": doc["description"][:100],
                    "score": round(float(movie_score["score"]), 3),
                }
            )
        return results
