"""Score how well each sentence, table row or step answers a question.

The search model turns the question and the text into vectors separately. A reranker reads both
together, which is slower but much better at finding the exact sentence. It therefore only
sees the few passages that search has already found.
"""
from typing import Protocol

from .config import Settings


class Reranker(Protocol):
    name: str
    # From this score on, the reranker is trusted to answer. Below it, the similarity check in
    # evidence.py decides, because this kind of model gives low scores to casual wording even
    # when the passage is right. Tuned only on questions marked "dev".
    confident_score: float
    # Also show the runner-up when its score is this close to the best one.
    close_second_margin: float

    def score(self, question: str, texts: list[str]) -> list[float]: ...


class LocalReranker:
    """A small cross-encoder (about 90 MB) that runs on this computer."""
    confident_score = 0.0
    close_second_margin = 1.5

    def __init__(self, settings: Settings, allow_download: bool = False):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.name = settings.reranker_model
        self._model = TextCrossEncoder(settings.reranker_model, cache_dir=str(settings.model_folder),
                                       local_files_only=not allow_download)

    def score(self, question: str, texts: list[str]) -> list[float]:
        return [float(score) for score in self._model.rerank(question, texts, batch_size=16)]


def create_reranker(settings: Settings) -> tuple[Reranker | None, str]:
    """Return the reranker, or None and a notice when it is switched off or not downloaded."""
    if settings.reranker == "off":
        return None, ""
    try:
        return LocalReranker(settings), ""
    except Exception:  # the model files are missing or damaged
        return None, ("The local reranker model was not found, so answers are less accurate. "
                      "Run: python -m rag_assistant download-model")
