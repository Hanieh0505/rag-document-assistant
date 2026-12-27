"""Validate uploaded files and extract their text with page and heading information."""
import io
import logging
import re
from collections import Counter
from pathlib import PurePosixPath, PureWindowsPath

from pypdf import PdfReader

from .models import Block, ExtractedDocument

ALLOWED_TYPES = {".pdf": "pdf", ".txt": "txt", ".md": "markdown", ".markdown": "markdown"}
LIST_ITEM = re.compile(r"^\s*(?:[-*+\u2022]|\d{1,3}[.)])\s+")
NUMBERED_HEADING = re.compile(r"^\d+(?:\.\d+)*[.)]?\s+[A-Z][A-Z0-9 ,&/()'-]+$")

# pypdf warns about small PDF defects; those lines may contain document content.
logging.getLogger("pypdf").setLevel(logging.CRITICAL)


class InvalidDocumentError(ValueError):
    """The file cannot be accepted. The message is safe to show to the user."""


def clean_file_name(file_name: str) -> str:
    """Drop any folder part and control characters from a file name sent by a browser."""
    name = PurePosixPath(PureWindowsPath(file_name or "").name).name
    name = "".join(character for character in name if character.isprintable()).strip()
    if not name or name in (".", ".."):
        raise InvalidDocumentError("The file has no valid name.")
    return name[-150:]


def file_extension(file_name: str) -> str:
    return PurePosixPath(file_name).suffix.lower()


def extract_document(file_name: str, content: bytes, max_bytes: int, max_pdf_pages: int = 500) -> ExtractedDocument:
    """Check a file and turn it into blocks of text. Raises InvalidDocumentError when it is unusable."""
    file_type = ALLOWED_TYPES.get(file_extension(file_name))
    if file_type is None:
        raise InvalidDocumentError("Unsupported file type. Please upload a PDF, TXT or Markdown file.")
    if not content:
        raise InvalidDocumentError("The file is empty.")
    if len(content) > max_bytes:
        raise InvalidDocumentError(f"The file is larger than the {max_bytes / 1024 / 1024:g} MB limit.")

    if file_type == "pdf":
        document = extract_pdf(content, max_pdf_pages)
    else:
        text = decode_text(content)
        blocks = extract_markdown(text) if file_type == "markdown" else extract_plain_text(text)
        document = ExtractedDocument(blocks=blocks, page_count=None)

    if not any(block.text.strip() for block in document.blocks):
        raise InvalidDocumentError(
            "No readable text was found. Scanned PDFs need text recognition (OCR) first."
            if file_type == "pdf" else "The file contains no readable text."
        )
    return document


def decode_text(content: bytes) -> str:
    if content.startswith((b"\xff\xfe", b"\xfe\xff")):
        encoding = "utf-16"
    else:
        encoding = "utf-8-sig"
    try:
        text = content.decode(encoding)
    except UnicodeDecodeError:
        raise InvalidDocumentError("The text encoding is not supported. Please save the file as UTF-8.") from None
    if "\x00" in text:
        raise InvalidDocumentError("The file looks like binary data, not text.")
    return text


# ---------- Markdown and plain text ----------

def classify_lines(lines: list[str]) -> str:
    if len(lines) >= 2 and all(line.lstrip().startswith("|") for line in lines):
        return "table"
    if LIST_ITEM.match(lines[0]):
        return "list"
    return "paragraph"


class BlockCollector:
    """Collects lines and turns each group into a block under the current headings."""

    def __init__(self):
        self.blocks: list[Block] = []
        self.headings: list[tuple[int, str]] = []
        self.lines: list[str] = []

    def start_heading(self, level: int, text: str):
        self.finish_block()
        self.headings = [heading for heading in self.headings if heading[0] < level] + [(level, text)]

    def finish_block(self, kind: str | None = None):
        if any(line.strip() for line in self.lines):
            kind = kind or classify_lines(self.lines)
            if kind == "table":
                text = clean_markdown_table(self.lines)
            elif kind == "paragraph":
                text = " ".join(line.strip() for line in self.lines)
            else:
                text = "\n".join(line.rstrip() for line in self.lines)
            self.blocks.append(Block(kind, text, tuple(text for _, text in self.headings)))
        self.lines = []


def clean_markdown_table(lines: list[str]) -> str:
    """Store tables as 'cell | cell' rows, without the |---| separator line."""
    rows = []
    for line in lines:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not all(re.fullmatch(r":?-+:?", cell) for cell in cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def extract_markdown(text: str) -> list[Block]:
    collector = BlockCollector()
    inside_code = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            collector.finish_block("list" if inside_code else None)
            inside_code = not inside_code
            continue
        if inside_code:
            collector.lines.append(line)
            continue
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*$", stripped)
        if heading:
            collector.start_heading(len(heading.group(1)), heading.group(2))
        elif not stripped:
            collector.finish_block()
        else:
            add_text_line(collector, stripped.removeprefix("> ") if stripped.startswith(">") else line)
    collector.finish_block()
    return merge_neighbouring_lists(collector.blocks)


def add_text_line(collector: BlockCollector, line: str):
    """A table or list that starts directly below a paragraph becomes its own block."""
    if collector.lines:
        was_table = collector.lines[-1].lstrip().startswith("|")
        is_table = line.lstrip().startswith("|")
        starts_list = LIST_ITEM.match(line) and not LIST_ITEM.match(collector.lines[0])
        if was_table != is_table or starts_list:
            collector.finish_block()
    collector.lines.append(line)


def extract_plain_text(text: str) -> list[Block]:
    """Headings in TXT files: underlined lines, or short lines written in CAPITALS."""
    collector = BlockCollector()
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        next_line = lines[index + 1].strip() if index + 1 < len(lines) else ""
        if stripped and len(stripped) <= 100 and re.fullmatch(r"={3,}|-{3,}", next_line):
            collector.start_heading(1 if next_line[0] == "=" else 2, stripped)
            index += 1
        elif is_capital_heading(stripped):
            is_first_line = not collector.blocks and not collector.headings
            collector.start_heading(1 if is_first_line else 2, stripped)
        elif not stripped:
            collector.finish_block()
        else:
            add_text_line(collector, lines[index])
        index += 1
    collector.finish_block()
    return merge_neighbouring_lists(collector.blocks)


def is_capital_heading(line: str) -> bool:
    letters = [character for character in line if character.isalpha()]
    if len(letters) < 4 or len(line) > 80 or line.endswith((".", ":", ";", ",")):
        return False
    return bool(NUMBERED_HEADING.match(line)) or all(letter.isupper() for letter in letters)


def merge_neighbouring_lists(blocks: list[Block]) -> list[Block]:
    """Numbered steps separated by blank lines still belong to one procedure."""
    merged: list[Block] = []
    for block in blocks:
        previous = merged[-1] if merged else None
        if (previous and block.kind == previous.kind == "list"
                and block.headings == previous.headings and block.page == previous.page):
            previous.text += "\n" + block.text
        else:
            merged.append(block)
    return merged


# ---------- PDF ----------

def extract_pdf(content: bytes, max_pages: int) -> ExtractedDocument:
    if b"%PDF-" not in content[:1024]:
        raise InvalidDocumentError("The file is not a valid PDF.")
    try:
        reader = PdfReader(io.BytesIO(content))
        if reader.is_encrypted:
            raise InvalidDocumentError("The PDF is password protected. Please upload an unprotected copy.")
        page_count = len(reader.pages)
        if page_count > max_pages:
            raise InvalidDocumentError(f"The PDF has more than {max_pages} pages.")
        pages = [read_pdf_lines(page) for page in reader.pages]
    except InvalidDocumentError:
        raise
    except Exception:  # pypdf raises many different errors for damaged files
        raise InvalidDocumentError("The PDF is damaged and cannot be read.") from None
    return ExtractedDocument(blocks=pdf_lines_to_blocks(remove_repeated_lines(pages)), page_count=page_count)


def read_pdf_lines(page) -> list[dict]:
    """Return the page's lines with their cells, height on the page and font size."""
    fragments = []

    def collect(text, current_matrix, text_matrix, _font, font_size):
        if text.strip():
            x = text_matrix[4] * current_matrix[0] + text_matrix[5] * current_matrix[2] + current_matrix[4]
            y = text_matrix[4] * current_matrix[1] + text_matrix[5] * current_matrix[3] + current_matrix[5]
            scale = abs(text_matrix[3] * current_matrix[3]) or 1
            fragments.append((x, y, font_size * scale, text))

    plain_text = page.extract_text(visitor_text=collect) or ""
    lines: list[dict] = []
    for x, y, size, text in fragments:
        for offset, part in enumerate(text.strip("\n").split("\n")):
            if not part.strip():
                continue
            line_y = y - offset * size * 1.2
            if lines and offset == 0 and abs(lines[-1]["y"] - line_y) < size * 0.4:
                lines[-1]["cells"].append((x, part.strip()))
            else:
                lines.append({"y": line_y, "size": size, "cells": [(x, part.strip())]})
    if not lines:
        lines = [{"y": -index * 12.0, "size": 10.0, "cells": [(0.0, line.strip())]}
                 for index, line in enumerate(plain_text.splitlines()) if line.strip()]
    return lines


def line_text(line: dict) -> str:
    return " ".join(text for _, text in line["cells"])


def remove_repeated_lines(pages: list[list[dict]]) -> list[list[dict]]:
    """Drop headers and footers: first or last lines that repeat on most pages."""
    if len(pages) < 3:
        return pages

    def shape(line):
        return re.sub(r"\d+", "#", line_text(line))

    counts = Counter()
    for lines in pages:
        counts.update({shape(line) for line in lines[:2] + lines[-2:]})
    repeated = {text for text, count in counts.items() if count > len(pages) * 0.6}
    result = []
    for lines in pages:
        last = len(lines) - 2
        result.append([line for index, line in enumerate(lines)
                       if not ((index < 2 or index >= last) and shape(line) in repeated)])
    return result


def pdf_lines_to_blocks(pages: list[list[dict]]) -> list[Block]:
    sizes = Counter()
    for lines in pages:
        for line in lines:
            sizes[round(line["size"], 1)] += len(line_text(line))
    if not sizes:
        return []
    body_size = sizes.most_common(1)[0][0]
    heading_sizes = sorted({size for size in sizes if size > body_size * 1.15}, reverse=True)

    collector = BlockCollector()
    for page_number, lines in enumerate(pages, start=1):
        first_new_block = len(collector.blocks)
        previous = None
        for line in lines:
            text = line_text(line)
            size = round(line["size"], 1)
            if size in heading_sizes and len(text) <= 150:
                collector.start_heading(heading_sizes.index(size) + 1, text)
                previous = None
                continue
            is_row = len(line["cells"]) >= 2
            if previous is not None:
                was_row = len(previous["cells"]) >= 2
                big_gap = abs(previous["y"] - line["y"]) > max(line["size"], previous["size"]) * 1.6
                if was_row != is_row or (big_gap and not is_row):
                    collector.finish_block("table" if was_row else None)
            if is_row:
                collector.lines.append("| " + " | ".join(cell for _, cell in line["cells"]) + " |")
            else:
                collector.lines.append(text)
            previous = line
        collector.finish_block("table" if previous and len(previous["cells"]) >= 2 else None)
        for block in collector.blocks[first_new_block:]:
            block.page = page_number
    return merge_neighbouring_lists(collector.blocks)
