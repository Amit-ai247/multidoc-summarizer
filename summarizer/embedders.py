"""Sentence -> vector. Same idea as the RAG project: unit-length vectors, so
dot product == cosine similarity. Any object with embed(list[str]) -> ndarray works."""

import numpy as np


def l2_normalize(matrix) -> np.ndarray:
    m = np.asarray(matrix, dtype="float32")
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return m / norms


class TfidfEmbedder:
    """Word-overlap vectors (no model download). Good for tests and a baseline,
    but it cannot see that 'PM resigned' and 'Prime Minister stepped down' match."""

    def embed(self, texts: list[str]) -> np.ndarray:
        from sklearn.feature_extraction.text import TfidfVectorizer

        matrix = TfidfVectorizer(stop_words="english").fit_transform(texts)
        return l2_normalize(matrix.toarray())


class SentenceTransformerEmbedder:
    """Meaning-aware vectors. Needs: pip install sentence-transformers (downloads ~90 MB once)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        return l2_normalize(self._model.encode(texts, show_progress_bar=False))


class OpenAIEmbedder:
    """Embeddings from the OpenAI API: no torch, no model download, so it fits a
    small container. The key is used for this request only and never stored."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small", batch_size: int = 96):
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key, max_retries=3, timeout=60)
        self._model = model
        self._batch_size = batch_size

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            response = self._client.embeddings.create(model=self._model, input=batch)
            vectors.extend(item.embedding for item in response.data)
        return l2_normalize(np.array(vectors, dtype="float32"))
