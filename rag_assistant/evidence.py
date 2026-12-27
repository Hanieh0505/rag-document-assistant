"""Find the exact sentences, rows or steps that answer a question, and decide if they are enough."""
import re
from collections.abc import Callable
from dataclasses import dataclass

from .embeddings import Embedder, relative_similarity
from .models import SearchResult, StoredChunk
from .reranking import Reranker
from .retrieval import TermWeights, search, weigh_terms
from .storage import WorkspaceStore
from .text_tools import STOP_WORDS, identifiers, important_terms, split_sentences, words

WEIGHT_SEMANTIC = 0.6
WEIGHT_TERM_COVERAGE = 0.4
# A part of a question needs some context from the whole question, and much more when it
# only says "it" or "they", as in "... and what does it cost?".
WEIGHT_WHOLE_QUESTION = 0.35
WEIGHT_WHOLE_QUESTION_WITH_PRONOUN = 0.60
# These two only change the order of units. They never help weak evidence pass the threshold.
MONEY_BONUS = 0.15
NUMBER_BONUS = 0.05
CLOSE_SECOND = 0.90  # also show the runner-up when it scores at least 90% of the best unit

QUESTION_PARTS = re.compile(
    r",?\s+and\s+(?=(?:what|how|when|who|which|where|why|is|are|does|do|can)\b)"
    # "..., and once a refund is approved how long does it take?"
    r"|,\s+and\s+(?=[^,?]*\b(?:what|how|when|who|which|where|why)\b)", re.IGNORECASE)
PRONOUN = re.compile(r"\b(?:it|they|them|its|their)\b", re.IGNORECASE)
MONEY_QUESTION = re.compile(r"\b(?:costs?|prices?|fees?|how much)\b", re.IGNORECASE)
NUMBER_QUESTION = re.compile(r"\b(?:when|how (?:long|many|much|often|quickly|soon|fast))\b", re.IGNORECASE)
PROCEDURE_QUESTION = re.compile(r"\bhow (?:do|can|should|to)\b|\bsteps?\b|\bprocedure\b|\bprocess\b", re.IGNORECASE)


@dataclass
class EvidenceUnit:
    """One sentence, table row or list item, together with the passage it comes from."""
    text: str
    chunk: StoredChunk


@dataclass
class QuestionPart:
    question: str
    units: list[EvidenceUnit]  # empty when the evidence is missing or weak
    best_score: float
    decided_by: str = "similarity"  # or "reranker"; the two use different score scales
    missing_word: str = ""  # a key word of the question that the documents do not cover


@dataclass
class Evidence:
    results: list[SearchResult]
    parts: list[QuestionPart]
    unknown_names: list[str]
    # An API writer may see the passages. This needs less than a local answer, because a language
    # model can recognise casual wording, but the passages must still be about the topic.
    may_be_sent: bool = False

    @property
    def is_sufficient(self) -> bool:
        return not self.unknown_names and any(part.units for part in self.parts)


def split_question(question: str) -> list[str]:
    parts = [part.strip(" ,") for part in QUESTION_PARTS.split(question)]
    return [part for part in parts if part]


def split_into_units(chunk: StoredChunk) -> list[EvidenceUnit]:
    if chunk.kind == "paragraph":
        texts = split_sentences(chunk.text)
    elif chunk.kind == "table":
        texts = table_rows_as_text(chunk.text)
    else:
        texts = [line.strip() for line in chunk.text.split("\n") if line.strip()]
    return [EvidenceUnit(text, chunk) for text in texts]


def table_rows_as_text(table: str) -> list[str]:
    """'Plan | Price' + 'Growth | $49' becomes 'Plan: Growth; Price: $49'."""
    lines = table.split("\n")
    header_position = next((i for i, line in enumerate(lines) if " | " in line), None)
    if header_position is None:
        return lines
    header = lines[header_position].split(" | ")
    texts = split_sentences(" ".join(lines[:header_position]))
    for line in lines[header_position + 1:]:
        cells = line.split(" | ")
        if len(cells) == len(header):
            texts.append("; ".join(f"{name}: {cell}" for name, cell in zip(header, cells)))
        else:  # merged or empty cells: do not guess which column a value belongs to
            texts.append(line)
    return texts


def find_unknown_names(store: WorkspaceStore, question: str) -> list[str]:
    """Identifiers and proper names in the question that no document mentions.

    'Is it HIPAA compliant?' cannot be answered by documents that never say HIPAA,
    even if a passage about security looks similar.
    """
    names = {name for name in identifiers(question)}
    for sentence in split_sentences(question):
        for word in re.findall(r"[^\W_][\w.'-]*", sentence)[1:]:
            word = word.strip(".'-").removesuffix("'s")
            if word[:1].isupper() and word.lower() not in STOP_WORDS and len(word) > 1:
                names.add(word)
    return sorted(name for name in names if store.count_chunks_containing(name) == 0)


def gather_evidence(store: WorkspaceStore, embedder: Embedder, question: str,
                    reranker: Reranker | None = None) -> Evidence:
    results = search(store, embedder, question)
    part_questions = split_question(question)
    if len(part_questions) > 1:
        known = {result.chunk.chunk_id for result in results}
        for part_question in part_questions:
            for result in search(store, embedder, part_question, limit=3):
                if result.chunk.chunk_id not in known:
                    known.add(result.chunk.chunk_id)
                    results.append(result)

    unknown_names = find_unknown_names(store, question)
    units = [unit for result in results for unit in split_into_units(result.chunk)]
    if not units:
        return Evidence(results, [QuestionPart(part, [], 0.0) for part in part_questions], unknown_names)

    texts = [f"{unit.chunk.section}: {unit.text}" for unit in units]
    parts = [choose_with_reranker(reranker, part_questions, index, units, texts) if reranker else None
             for index in range(len(part_questions))]
    if None in parts:
        unit_vectors = embedder.embed_passages(texts)
        parts = [part or choose_by_similarity(store, embedder, question, part_question, units, unit_vectors)
                 for part, part_question in zip(parts, part_questions)]
    evidence = Evidence(results, parts, unknown_names)
    closest = max(result.semantic_similarity for result in results)
    evidence.may_be_sent = not unknown_names and (evidence.is_sufficient
                                                  or closest >= embedder.minimum_similarity_to_send)
    return evidence


def choose_with_reranker(reranker: Reranker, part_questions: list[str], index: int,
                         units: list[EvidenceUnit], texts: list[str]) -> QuestionPart | None:
    """Let the reranker choose. Returns None when it is not confident."""
    part_question = part_questions[index]
    scores = reranker.score(part_question, texts)
    if index > 0 and PRONOUN.search(part_question):
        # "What does it cost?" only makes sense together with the part before it.
        with_context = reranker.score(f"{part_questions[index - 1]}, {part_question}", texts)
        scores = [max(alone, (alone + context) / 2) for alone, context in zip(scores, with_context)]
    part = choose_units(part_question, units, scores, reranker.confident_score,
                        close_second=lambda best: best - reranker.close_second_margin)
    part.decided_by = "reranker"
    return part if part.units else None


def choose_by_similarity(store: WorkspaceStore, embedder: Embedder, question: str, part_question: str,
                         units: list[EvidenceUnit], unit_vectors) -> QuestionPart:
    """Choose with sentence similarity and shared words. Handles casual wording better."""
    scores = score_units(store, embedder, part_question, units, unit_vectors)
    if part_question != question:
        whole_weight = (WEIGHT_WHOLE_QUESTION_WITH_PRONOUN if PRONOUN.search(part_question)
                        else WEIGHT_WHOLE_QUESTION)
        whole_scores = score_units(store, embedder, question, units, unit_vectors)
        scores = [(1 - whole_weight) * part + whole_weight * whole for part, whole in zip(scores, whole_scores)]
    add_identifier_bonus(part_question, units, scores)
    part = choose_units(part_question, units, scores, embedder.minimum_evidence_score,
                        close_second=lambda best: best * CLOSE_SECOND, bonus=answer_type_bonus)
    if part.units:
        part.missing_word = find_missing_word(store, embedder, part_question, part.units)
        if part.missing_word:
            part.units = []
    return part


def find_missing_word(store: WorkspaceStore, embedder: Embedder, question: str, units: list[EvidenceUnit]) -> str:
    """Find a key question word that is missing from all documents and unrelated to the evidence.

    "Does the mobile app work offline?" matches the passage about the mobile app, but
    "offline" appears nowhere, so that passage cannot answer it. The rule is skipped when
    the question shares no word with the evidence (a full paraphrase) or names an exact
    identifier that the evidence contains.
    """
    evidence_text = " ".join(f"{unit.chunk.section} {unit.text}" for unit in units)
    if not important_terms(question) & important_terms(evidence_text):
        return ""
    if identifiers(question) & identifiers(evidence_text):
        return ""
    missing = [word for word in dict.fromkeys(words(question))
               if word not in STOP_WORDS and not word[0].isdigit()
               and not important_terms(word) <= important_terms(evidence_text)
               and store.count_chunks_containing(word) == 0]
    if not missing:
        return ""
    evidence_words = sorted({word for word in words(evidence_text) if word not in STOP_WORDS})
    similarities = embedder.embed_passages(missing) @ embedder.embed_passages(evidence_words).T
    closest = similarities.max(axis=1)
    return next((word for word, value in zip(missing, closest) if value < embedder.related_word_similarity), "")


def score_units(store: WorkspaceStore, embedder: Embedder, question: str,
                units: list[EvidenceUnit], unit_vectors) -> list[float]:
    terms: TermWeights = weigh_terms(store, question)
    similarities = unit_vectors @ embedder.embed_question(question)
    scores = []
    for unit, similarity in zip(units, similarities):
        # Words in the unit itself count fully, words that are only in the heading count half.
        coverage = (terms.coverage(unit.text) + terms.coverage(f"{unit.chunk.section} {unit.text}")) / 2
        scores.append(WEIGHT_SEMANTIC * relative_similarity(embedder, float(similarity))
                      + WEIGHT_TERM_COVERAGE * coverage)
    return scores


def add_identifier_bonus(question: str, units: list[EvidenceUnit], scores: list[float]):
    wanted_identifiers = identifiers(question)
    for index, unit in enumerate(units):
        if wanted_identifiers & identifiers(unit.text):
            scores[index] += 0.5


def answer_type_bonus(question: str, text: str) -> float:
    """Prefer an amount of money for 'what does it cost' and a number for 'how long'."""
    if MONEY_QUESTION.search(question) and re.search(r"[$\u20ac\u00a3]\s?\d", text):
        return MONEY_BONUS
    if NUMBER_QUESTION.search(question) and re.search(r"\d", text):
        return NUMBER_BONUS
    return 0.0


def choose_units(question: str, units: list[EvidenceUnit], scores: list[float], minimum_score: float,
                 close_second: Callable[[float], float],
                 bonus: Callable[[str, str], float] = lambda question, text: 0.0) -> QuestionPart:
    """Pick the best unit, plus a close second, if the evidence is strong enough."""
    ranked = sorted(((score + bonus(question, unit.text), score, unit) for unit, score in zip(units, scores)),
                    key=lambda item: -item[0])
    best_rank, best_score, best_unit = ranked[0]
    if best_score < minimum_score:
        return QuestionPart(question, [], best_score)
    if best_unit.chunk.kind == "list" and PROCEDURE_QUESTION.search(question):
        # A procedure is only useful with all its steps.
        return QuestionPart(question, [EvidenceUnit(best_unit.chunk.text, best_unit.chunk)], best_score)
    chosen = [best_unit]
    for rank, score, unit in ranked[1:]:
        if rank < close_second(best_rank) or score < minimum_score:
            break
        if unit.text != best_unit.text:
            chosen.append(unit)
            break
    return QuestionPart(question, chosen, best_score)
