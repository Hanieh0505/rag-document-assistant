"""Hybrid retrieval: keyword search + semantic search, merged and then reranked."""
import math
from dataclasses import dataclass

from .embeddings import Embedder, relative_similarity
from .models import SearchResult
from .storage import WorkspaceStore
from .text_tools import STOP_WORDS, identifiers, important_terms, words

CANDIDATES_PER_SEARCH = 20
RANK_FUSION_CONSTANT = 60  # the usual value for reciprocal rank fusion

# Reranking weights. They add up to 1; an exact identifier match is added on top.
WEIGHT_SEMANTIC = 0.45
WEIGHT_TERM_COVERAGE = 0.35
WEIGHT_HEADING_COVERAGE = 0.10
WEIGHT_FUSED_RANK = 0.10
IDENTIFIER_BONUS = 0.50


@dataclass
class TermWeights:
    """How rare each important question word is in this workspace (rare = more important)."""
    weights: dict[str, float]

    def coverage(self, text: str) -> float:
        """Share of the question's important words found in the text, from 0 to 1."""
        total = sum(self.weights.values())
        if not total:
            return 0.0
        found = important_terms(text)
        return sum(weight for term, weight in self.weights.items() if term in found) / total


def weigh_terms(store: WorkspaceStore, question: str) -> TermWeights:
    chunk_total = store.count_chunks()
    weights = {}
    for word in words(question):
        if word in STOP_WORDS:
            continue
        found_in = store.count_chunks_containing(word)
        weight = math.log(1 + (chunk_total + 1) / (found_in + 1))
        for term in important_terms(word):
            weights[term] = weight
    return TermWeights(weights)


def search(store: WorkspaceStore, embedder: Embedder, question: str, limit: int = 6) -> list[SearchResult]:
    """Return the best passages of one workspace for a question."""
    search_words = [word for word in words(question) if word not in STOP_WORDS]
    keyword_ids = store.keyword_search(search_words, CANDIDATES_PER_SEARCH)
    similarities = semantic_similarities(store, embedder, question)
    semantic_ids = sorted(similarities, key=lambda chunk_id: -similarities[chunk_id])[:CANDIDATES_PER_SEARCH]

    fused = fuse_ranks([keyword_ids, semantic_ids])
    chunks = store.load_chunks(list(fused))
    keyword_ranks = {chunk_id: rank for rank, chunk_id in enumerate(keyword_ids, start=1)}
    semantic_ranks = {chunk_id: rank for rank, chunk_id in enumerate(semantic_ids, start=1)}
    results = [
        SearchResult(chunk=chunks[chunk_id], score=fused_score,
                     semantic_similarity=similarities.get(chunk_id, 0.0),
                     keyword_rank=keyword_ranks.get(chunk_id), semantic_rank=semantic_ranks.get(chunk_id))
        for chunk_id, fused_score in fused.items() if chunk_id in chunks
    ]
    return rerank(store, embedder, question, results)[:limit]


def semantic_similarities(store: WorkspaceStore, embedder: Embedder, question: str) -> dict[int, float]:
    chunk_ids, vectors = store.load_embeddings(embedder.name)
    if not chunk_ids:
        return {}
    # All vectors have length 1, so the dot product is the cosine similarity.
    return dict(zip(chunk_ids, (vectors @ embedder.embed_question(question)).tolist()))


def fuse_ranks(rankings: list[list[int]]) -> dict[int, float]:
    """Reciprocal rank fusion: a passage ranked high in both lists wins. Scaled to 0..1."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (RANK_FUSION_CONSTANT + rank)
    best_possible = len(rankings) / (RANK_FUSION_CONSTANT + 1)
    return {chunk_id: score / best_possible for chunk_id, score in scores.items()}


def rerank(store: WorkspaceStore, embedder: Embedder, question: str,
           results: list[SearchResult]) -> list[SearchResult]:
    """Order candidates with a transparent weighted score instead of a second neural model."""
    terms = weigh_terms(store, question)
    wanted_identifiers = identifiers(question)
    for result in results:
        chunk = result.chunk
        full_text = f"{chunk.section} {chunk.text}"
        result.score = (
            WEIGHT_SEMANTIC * relative_similarity(embedder, result.semantic_similarity)
            + WEIGHT_TERM_COVERAGE * terms.coverage(full_text)
            + WEIGHT_HEADING_COVERAGE * terms.coverage(chunk.section)
            + WEIGHT_FUSED_RANK * result.score
        )
        if wanted_identifiers & identifiers(full_text):
            result.score += IDENTIFIER_BONUS
    return sorted(results, key=lambda result: (-result.score, result.chunk.chunk_id))
