"""Turn text into vectors for semantic search. Everything here runs on this computer."""
import zlib
from typing import Protocol

import numpy as np

from .config import Settings
from .text_tools import stem, words


class Embedder(Protocol):
    name: str
    # Raw similarity values differ between embedders. The assistant maps the range
    # [unrelated_similarity, strong_similarity] to 0..1 before comparing with thresholds.
    unrelated_similarity: float
    strong_similarity: float
    # Below this evidence score the assistant abstains. Each embedder has its own value because
    # scores are distributed differently. Tuned only on questions marked "dev".
    minimum_evidence_score: float
    # Two single words at least this similar count as related, such as "leak" and "breach".
    related_word_similarity: float
    # An API writer sees passages only if the closest one is at least this similar to the question.
    minimum_similarity_to_send: float

    def embed_passages(self, texts: list[str]) -> np.ndarray: ...
    def embed_question(self, question: str) -> np.ndarray: ...


def relative_similarity(embedder: Embedder, similarity: float) -> float:
    span = embedder.strong_similarity - embedder.unrelated_similarity
    return float(np.clip((similarity - embedder.unrelated_similarity) / span, 0.0, 1.0))


class LocalModelEmbedder:
    """A small neural model (about 65 MB) that understands paraphrases."""
    unrelated_similarity = 0.50
    strong_similarity = 0.85
    minimum_evidence_score = 0.34
    related_word_similarity = 0.715
    minimum_similarity_to_send = 0.55

    def __init__(self, settings: Settings, allow_download: bool = False):
        from fastembed import TextEmbedding
        self.name = settings.embedding_model
        self._model = TextEmbedding(
            settings.embedding_model, cache_dir=str(settings.model_folder),
            local_files_only=not allow_download,
        )

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return normalize(np.array(list(self._model.embed(texts, batch_size=16)), dtype=np.float32))

    def embed_question(self, question: str) -> np.ndarray:
        return normalize(np.array(list(self._model.query_embed(question)), dtype=np.float32))[0]


class HashingEmbedder:
    """Fallback without any model file: compares words and parts of words, not meaning."""
    name = "hashing-v1"
    unrelated_similarity = 0.05
    strong_similarity = 0.60
    minimum_evidence_score = 0.42
    related_word_similarity = 0.30
    minimum_similarity_to_send = 0.15
    size = 1024

    def embed_passages(self, texts: list[str]) -> np.ndarray:
        return normalize(np.array([self._vector(text) for text in texts], dtype=np.float32))

    def embed_question(self, question: str) -> np.ndarray:
        return self.embed_passages([question])[0]

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(self.size, dtype=np.float32)
        for word in words(text):
            root = stem(word)
            padded = f"#{root}#"
            features = [(root, 1.0)] + [(padded[i:i + 4], 0.3) for i in range(len(padded) - 3)]
            for feature, weight in features:
                number = zlib.crc32(feature.encode())
                vector[number % self.size] += weight if number & 0x80000000 else -weight
        return vector


def normalize(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(lengths, 1e-9)


def create_embedder(settings: Settings) -> tuple[Embedder, str]:
    """Return the embedder and a notice for the user (empty when all is normal)."""
    if settings.embedding_backend == "hashing":
        return HashingEmbedder(), "Semantic search uses the basic built-in fallback (EMBEDDING_BACKEND=hashing)."
    try:
        return LocalModelEmbedder(settings), ""
    except Exception:  # the model files are missing or damaged
        return HashingEmbedder(), (
            "The local search model was not found, so a basic fallback is active. "
            "Run: python -m rag_assistant download-model"
        )
