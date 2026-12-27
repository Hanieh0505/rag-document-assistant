"""Write answers from evidence only. Every statement carries the numbers of its sources."""
import logging
import re

from pydantic import BaseModel

from .evidence import Evidence
from .models import Answer, Citation, Statement, StoredChunk
from .text_tools import NUMBER_PATTERN, important_terms

logger = logging.getLogger(__name__)

NOT_FOUND = "The documents in this workspace do not contain the answer."
MINIMUM_SUPPORTED_TERMS = 0.6

MINIMUM_FAMILIAR_TERMS = 0.5
MAX_PASSAGES_TO_SEND = 6


class QuotedSource(BaseModel):
    number: int
    quote: str


class WrittenStatement(BaseModel):
    text: str
    sources: list[QuotedSource]


class WrittenAnswer(BaseModel):
    """What an API writer must return. Nothing in it is trusted before check_written_answer."""
    can_answer: bool
    complete: bool
    statements: list[WrittenStatement]


class ApiUnavailableError(Exception):
    """The message is written by us and is safe to show and to log."""

    def __init__(self, message: str, temporary: bool):
        super().__init__(message)
        self.temporary = temporary  # True when the next request may work


class UnusableAnswerError(ApiUnavailableError):
    """The API replied, but the reply was blocked, cut off or in the wrong format."""

    def __init__(self, message: str):
        super().__init__(message, temporary=True)


def is_supported(statement: str, passages: list[str]) -> bool:
    """A simple check: all numbers and most important words must appear in the cited passages.

    It catches invented numbers and unrelated text. It does not understand meaning, so it
    can miss a statement that reverses its source.
    """
    source_text = " ".join(passages)
    if not set(NUMBER_PATTERN.findall(statement)) <= set(NUMBER_PATTERN.findall(source_text)):
        return False
    terms = important_terms(statement)
    if not terms:
        return False
    return len(terms & important_terms(source_text)) / len(terms) >= MINIMUM_SUPPORTED_TERMS


def passage_with_section(chunk: StoredChunk) -> str:
    return f"{chunk.section}\n{chunk.text}"


def build_citations(chunks: list[StoredChunk]) -> list[Citation]:
    return [Citation(number=number, document_id=chunk.document_id, file_name=chunk.file_name,
                     section=chunk.section, page_start=chunk.page_start, page_end=chunk.page_end,
                     passage=chunk.text)
            for number, chunk in enumerate(chunks, start=1)]


def abstain(question: str, reason: str, writer: str = "local") -> Answer:
    return Answer(question=question, answered=False, writer=writer, reason=reason)


def missing_parts_notice(evidence: Evidence) -> str:
    missing = [part.question.rstrip("?") for part in evidence.parts if not part.units]
    return f"No supported answer was found for: {'; '.join(missing)}." if missing else ""


def explain_abstention(evidence: Evidence) -> str:
    """Why our own checks do not allow an answer. Empty when the evidence is good enough."""
    if evidence.unknown_names:
        return f"No document mentions: {', '.join(evidence.unknown_names)}."
    if evidence.is_sufficient:
        return ""
    missing_words = [part.missing_word for part in evidence.parts if part.missing_word]
    if missing_words:
        return f"No passage covers this word or a close match: {', '.join(missing_words)}."
    return "No passage was relevant enough to support an answer."


def write_local_answer(question: str, evidence: Evidence) -> Answer:
    """Quote the best sentences, table rows or procedure for each part of the question."""
    reason = explain_abstention(evidence)
    if reason:
        return abstain(question, reason)
    chunks: list[StoredChunk] = []
    statements: list[Statement] = []
    for unit in [unit for part in evidence.parts for unit in part.units]:
        if any(statement.text == unit.text for statement in statements):
            continue
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        if unit.chunk.chunk_id not in chunk_ids:
            chunks.append(unit.chunk)
            chunk_ids.append(unit.chunk.chunk_id)
        statements.append(Statement(unit.text, [chunk_ids.index(unit.chunk.chunk_id) + 1]))
    return Answer(question=question, answered=True, statements=statements,
                  citations=build_citations(chunks), reason=missing_parts_notice(evidence))


# ---------- answers written by an API ----------

def passages_to_send(evidence: Evidence) -> list[StoredChunk]:
    return [result.chunk for result in evidence.results[:MAX_PASSAGES_TO_SEND]]


def find_quote(quote: str, chunk: StoredChunk) -> str:
    """Find a quote in its source and return the original wording, or "" if it is not there.

    Only spaces and punctuation may differ, for example the "|" between table cells.
    """
    quoted_words = re.findall(r"[^\W_]+", quote)
    if not quoted_words:
        return ""
    pattern = r"(?<!\w)" + r"[\W_]+".join(map(re.escape, quoted_words)) + r"(?!\w)"
    match = re.search(pattern, chunk.text, re.IGNORECASE) or re.search(pattern, chunk.section, re.IGNORECASE)
    return match.group(0) if match else ""


def is_consistent(statement: str, question: str, passages: list[str]) -> bool:
    """A looser check than is_supported, for statements that already have a verified quote.

    A generated answer may repeat words of the question ("money back" for "refund"). Numbers must
    still come from the sources or the question, and some words must come from the sources.
    """
    source_text = " ".join(passages)
    known_text = f"{question} {source_text}"
    if not set(NUMBER_PATTERN.findall(statement)) <= set(NUMBER_PATTERN.findall(known_text)):
        return False
    terms = important_terms(statement)
    if not terms & important_terms(source_text):
        return False
    return len(terms & important_terms(known_text)) / len(terms) >= MINIMUM_FAMILIAR_TERMS


def check_written_answer(question: str, written: WrittenAnswer, chunks: list[StoredChunk],
                         writer: str, label: str) -> Answer:
    """Keep only statements whose quotes are really in the cited passages."""
    if not written.can_answer or not written.statements:
        return abstain(question, f"{label} found no answer in the retrieved passages.", writer)
    used_chunks: list[StoredChunk] = []
    statements: list[Statement] = []
    removed = 0
    for item in written.statements:
        quotes: dict[int, str] = {}
        for source in item.sources:
            if 1 <= source.number <= len(chunks):
                quote = find_quote(source.quote, chunks[source.number - 1])
                if quote:
                    quotes[source.number] = quote
        sources = [chunks[number - 1] for number in quotes]
        if not is_consistent(item.text, question, [passage_with_section(chunk) for chunk in sources]):
            removed += 1
            continue
        for chunk in sources:
            if chunk not in used_chunks:
                used_chunks.append(chunk)
        statements.append(Statement(item.text, [used_chunks.index(chunk) + 1 for chunk in sources],
                                    list(quotes.values())))
    if not statements:
        return abstain(question, "No statement could be verified against the documents.", writer)
    reasons = ["" if written.complete else "The documents answer only part of the question.",
               f"{removed} unverified statement(s) were removed." if removed else ""]
    return Answer(question=question, answered=True, statements=statements, citations=build_citations(used_chunks),
                  writer=writer, reason=" ".join(filter(None, reasons)))


def write_answer(question: str, evidence: Evidence, api_writer=None) -> Answer:
    """Use the API writer if there is one and our own checks allow it. Otherwise answer locally."""
    local_answer = write_local_answer(question, evidence)
    if api_writer is None or not evidence.may_be_sent:
        return local_answer
    chunks = passages_to_send(evidence)
    try:
        written = api_writer.ask(question, chunks)
    except ApiUnavailableError as error:
        logger.warning("%s The local mode was used.", error)
        local_answer.notice = f"{error} This result comes from the local mode."
        return local_answer
    return check_written_answer(question, written, chunks, api_writer.name, api_writer.label)
