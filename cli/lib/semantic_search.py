from pathlib import Path
import re

from sentence_transformers import SentenceTransformer
import numpy as np

from parse_json import load_movies

EMBEDDINGS_PATH = Path("cache/movie_embeddings.npy")


def semantic_chunk_text(text: str, max_chunk_size: int = 4, overlap: int = 0) -> list[str]:
    if max_chunk_size <= 0:
        raise ValueError("--max-chunk-size must be greater than zero")
    if not 0 <= overlap < max_chunk_size:
        raise ValueError("--overlap must be non-negative and less than --max-chunk-size")

    text = text.strip()
    if not text:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", text)
    if len(sentences) == 1 and not text.endswith((".", "!", "?")):
        return [text]

    sentences = [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]
    chunks = []
    step = max_chunk_size - overlap
    for start in range(0, len(sentences), step):
        chunk = " ".join(sentences[start : start + max_chunk_size]).strip()
        if chunk:
            chunks.append(chunk)
        if start + max_chunk_size >= len(sentences):
            break
    return chunks


def verify_model():
    semantic_search = SemanticSearch()
    print(f"Model loaded: {semantic_search.model}")
    print(f"Max sequence length: {semantic_search.model.max_seq_length}")


def embed_text(text: str):
    semantic_search = SemanticSearch()
    embedding = semantic_search.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")


def verify_embeddings():
    semantic_search = SemanticSearch()
    documents = load_movies("data/movies.json")
    embeddings = semantic_search.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)


class SemanticSearch:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model = SentenceTransformer(model_name)
        self.embeddings = None
        self.documents = None
        self.document_map = {}

    def generate_embedding(self, text: str):
        if not text.strip():
            raise ValueError("Text must not be empty or contain only whitespace.")
        result = self.model.encode([text])
        return result[0]

    def build_embeddings(self, documents):
        self.documents = documents
        self.document_map = {document["id"]: document for document in documents}
        movie_strings = [
            f"{document['title']}: {document['description']}" for document in documents
        ]
        self.embeddings = self.model.encode(movie_strings, show_progress_bar=True)
        EMBEDDINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.save(EMBEDDINGS_PATH, self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents):
        self.documents = documents
        self.document_map = {document["id"]: document for document in documents}
        if EMBEDDINGS_PATH.exists():
            self.embeddings = np.load(EMBEDDINGS_PATH)
            if len(self.embeddings) == len(documents):
                return self.embeddings
        return self.build_embeddings(documents)

    def search(self, query, limit):
        if self.embeddings is None:
            raise ValueError(
                "No embeddings loaded. Call `load_or_create_embeddings` first."
            )
        query_embedding = self.generate_embedding(query)
        matches = []
        for embedding, document in zip(self.embeddings, self.documents):
            similarity_score = cosine_similarity(query_embedding, embedding)
            matches.append((similarity_score, document))

        matches.sort(key=lambda match: match[0], reverse=True)
        return [
            {
                "score": score,
                "title": document["title"],
                "description": document["description"],
            }
            for score, document in matches[: max(0, limit)]
        ]


def embed_query_text(query):
    semantic_search = SemanticSearch()
    embedding = semantic_search.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")


def semantic_search(query, limit):
    search_engine = SemanticSearch()
    documents = load_movies("data/movies.json")
    search_engine.load_or_create_embeddings(documents)
    results = search_engine.search(query, limit)
    for index, result in enumerate(results, start=1):
        print(f"{index}. {result['title']} (score: {result['score']:.4f})")
        print(f"  {result['description'][:100]}...")
        print()
