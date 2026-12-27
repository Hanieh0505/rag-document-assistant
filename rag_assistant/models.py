"""Plain data objects passed between the modules."""
from dataclasses import dataclass, field


@dataclass
class Block:
    """One piece of a document: a paragraph, a table, or a list."""
    kind: str  # "paragraph", "table" or "list"
    text: str
    headings: tuple[str, ...] = ()
    page: int | None = None  # only PDFs have pages


@dataclass
class ExtractedDocument:
    blocks: list[Block]
    page_count: int | None


@dataclass
class Chunk:
    """A passage that is searched and cited as one unit."""
    text: str
    kind: str
    headings: tuple[str, ...]
    page_start: int | None
    page_end: int | None

    @property
    def section(self) -> str:
        return " > ".join(self.headings)


@dataclass
class StoredChunk(Chunk):
    chunk_id: int = 0
    document_id: str = ""
    file_name: str = ""


@dataclass
class SearchResult:
    chunk: StoredChunk
    score: float
    semantic_similarity: float
    keyword_rank: int | None
    semantic_rank: int | None


@dataclass
class Statement:
    """One claim in an answer, with the numbers of the sources that support it."""
    text: str
    citation_numbers: list[int]
    quotes: list[str] = field(default_factory=list)  # exact source text behind a generated statement


@dataclass
class Citation:
    number: int
    document_id: str
    file_name: str
    section: str
    page_start: int | None
    page_end: int | None
    passage: str


@dataclass
class Answer:
    question: str
    answered: bool
    statements: list[Statement] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    writer: str = "local"
    reason: str = ""  # why the assistant abstained, or what is missing
    notice: str = ""  # a problem with the API writer
    evidence: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return " ".join(statement.text for statement in self.statements)
