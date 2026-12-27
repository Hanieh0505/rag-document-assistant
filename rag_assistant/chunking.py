"""Structure-aware chunking.

Rules:
1. A chunk never crosses a section heading, so a citation always points to one section.
2. Tables and procedures stay whole when they fit. A large table is split between rows and
   repeats its header row; a large procedure is split between steps.
3. Long prose is split between sentences, with a small sentence overlap.
"""
import re

from .ingestion import LIST_ITEM
from .models import Block, Chunk
from .text_tools import split_sentences, word_count

TARGET_WORDS = 180      # prose is packed up to about this size
MAX_TABLE_OR_LIST_WORDS = 280  # stays below the 512-token limit of the embedding model
OVERLAP_WORDS = 35


def chunk_document(blocks: list[Block]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section_blocks in group_by_section(blocks):
        chunks.extend(chunk_section(section_blocks))
    return chunks


def group_by_section(blocks: list[Block]) -> list[list[Block]]:
    groups: list[list[Block]] = []
    for block in blocks:
        if groups and groups[-1][0].headings == block.headings:
            groups[-1].append(block)
        else:
            groups.append([block])
    return groups


def chunk_section(blocks: list[Block]) -> list[Chunk]:
    chunks: list[Chunk] = []
    prose: list[Block] = []
    for block in blocks:
        if block.kind == "paragraph":
            prose.append(block)
            continue
        # A short introduction such as "All prices are in US dollars" stays with its table or list.
        introduction = None
        if prose and word_count(prose[-1].text) <= 60 and prose[-1].page == block.page:
            introduction = prose.pop()
        chunks.extend(chunk_prose(prose))
        prose = []
        chunks.extend(chunk_table_or_list(block, introduction))
    chunks.extend(chunk_prose(prose))
    return chunks


def chunk_prose(paragraphs: list[Block]) -> list[Chunk]:
    chunks: list[Chunk] = []
    sentences: list[tuple[str, int | None]] = []  # (sentence, page)
    has_new_text = False

    def finish():
        chunks.append(Chunk(
            text=" ".join(text for text, _ in sentences), kind="paragraph",
            headings=paragraphs[0].headings,
            page_start=sentences[0][1], page_end=sentences[-1][1],
        ))

    for paragraph in paragraphs:
        for sentence in split_long_sentence(paragraph.text):
            size = sum(word_count(text) for text, _ in sentences)
            if has_new_text and size + word_count(sentence) > TARGET_WORDS:
                finish()
                sentences = overlap_sentences(sentences)
                has_new_text = False
            sentences.append((sentence, paragraph.page))
            has_new_text = True
    if has_new_text:
        finish()
    return chunks


def split_long_sentence(text: str) -> list[str]:
    """Split text into sentences. Text without punctuation is cut at the word limit."""
    result = []
    for sentence in split_sentences(text):
        parts = sentence.split()
        result.extend(" ".join(parts[start:start + TARGET_WORDS]) for start in range(0, len(parts), TARGET_WORDS))
    return result


def overlap_sentences(sentences: list[tuple[str, int | None]]) -> list[tuple[str, int | None]]:
    """The last complete sentences, up to OVERLAP_WORDS words."""
    kept: list[tuple[str, int | None]] = []
    size = 0
    for sentence in reversed(sentences):
        size += word_count(sentence[0])
        if size > OVERLAP_WORDS:
            break
        kept.insert(0, sentence)
    return kept


def chunk_table_or_list(block: Block, introduction: Block | None) -> list[Chunk]:
    lines = block.text.split("\n")
    if block.kind == "table":
        repeated_lines, items = lines[:1], lines[1:]
    else:
        repeated_lines, items = [], group_list_items(lines)

    intro_text = [introduction.text] if introduction else []
    groups: list[list[str]] = [[]]
    size = 0
    for item in items:
        if groups[-1] and size + word_count(item) > MAX_TABLE_OR_LIST_WORDS:
            groups.append([])
            size = 0
        groups[-1].append(item)
        size += word_count(item)
    return [Chunk("\n".join(intro_text + repeated_lines + group), block.kind, block.headings, block.page, block.page)
            for group in groups]


def group_list_items(lines: list[str]) -> list[str]:
    """Keep continuation lines and nested points together with their list item."""
    items: list[str] = []
    for line in lines:
        starts_top_level_item = LIST_ITEM.match(line) and not re.match(r"^\s{2,}", line)
        if items and not starts_top_level_item:
            items[-1] += "\n" + line
        else:
            items.append(line)
    return items
