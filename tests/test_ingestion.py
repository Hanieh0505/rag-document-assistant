import pytest

from rag_assistant.config import Settings
from rag_assistant.ingestion import InvalidDocumentError, clean_file_name, extract_document

from .conftest import make_pdf

ONE_MB = 1024 * 1024


def extract(name, content, max_bytes=ONE_MB):
    return extract_document(name, content, max_bytes)


def test_markdown_keeps_heading_path_and_block_kinds():
    text = b"# Guide\n\nHello there.\n\n## Prices\n\nIntro line\n| A | B |\n|---|---|\n| 1 | 2 |\n\n## Steps\n1. One\n2. Two\n"
    blocks = extract("guide.md", text).blocks
    assert [(block.kind, block.headings) for block in blocks] == [
        ("paragraph", ("Guide",)), ("paragraph", ("Guide", "Prices")),
        ("table", ("Guide", "Prices")), ("list", ("Guide", "Steps")),
    ]
    assert blocks[2].text == "A | B\n1 | 2"


def test_plain_text_headings():
    blocks = extract("rules.txt", b"TERMS\n\n1. FIRST RULE\nBe kind.\n\nLast Part\n---------\nThe end.\n").blocks
    assert blocks[0].headings == ("TERMS", "1. FIRST RULE")
    assert blocks[1].headings == ("TERMS", "Last Part")


def test_pdf_keeps_pages_and_headings():
    document = extract("a.pdf", make_pdf([
        [(18, "First Topic"), (10, "The first page explains apples in some detail.")],
        [(18, "Second Topic"), (10, "The second page explains pears in some detail.")],
    ]))
    assert document.page_count == 2
    assert [(block.page, block.headings) for block in document.blocks] == [(1, ("First Topic",)), (2, ("Second Topic",))]


def test_sample_pdf_table_procedure_and_footer():
    folder = Settings().sample_folder
    pricing = extract("p.pdf", (folder / "pricing_guide_2026.pdf").read_bytes())
    table = next(block for block in pricing.blocks if block.kind == "table")
    assert "Growth | $49 | $41 | 50 | 100 GB" in table.text and table.page == 1
    assert not any("Page 1" in block.text for block in pricing.blocks)
    procedures = extract("i.pdf", (folder / "internal_procedures.pdf").read_bytes())
    steps = next(block for block in procedures.blocks if "FIN-207" in block.text)
    assert steps.kind == "list" and steps.text.count("\n") == 4


@pytest.mark.parametrize("name, content, message", [
    ("virus.exe", b"hello", "Unsupported file type"),
    ("no_extension", b"hello", "Unsupported file type"),
    ("empty.txt", b"", "empty"),
    ("spaces.txt", b"  \n \n", "no readable text"),
    ("binary.txt", b"abc\x00\x01", "binary"),
    ("latin.txt", b"caf\xe9", "UTF-8"),
    ("fake.pdf", b"this is not a pdf", "not a valid PDF"),
    ("damaged.pdf", b"%PDF-1.7\nbroken content", "damaged"),
])
def test_invalid_files_are_rejected(name, content, message):
    with pytest.raises(InvalidDocumentError, match=message):
        extract(name, content)


def test_truncated_pdf_does_not_crash():
    content = make_pdf([[(10, "Some text")]])
    try:
        extract("cut.pdf", content[: len(content) // 2])
    except InvalidDocumentError:
        pass  # rejecting is fine; any other error would fail this test


def test_size_limit_password_and_scanned_pdf():
    with pytest.raises(InvalidDocumentError, match="larger than"):
        extract("big.txt", b"a" * 2000, max_bytes=1000)
    with pytest.raises(InvalidDocumentError, match="password"):
        extract("locked.pdf", make_pdf([[(10, "Secret")]], password="test-only"))
    with pytest.raises(InvalidDocumentError, match="OCR"):
        extract("scan.pdf", make_pdf([[]]))


def test_file_names_lose_folders_and_control_characters():
    assert clean_file_name("..\\..\\secret/plan\n.pdf") == "plan.pdf"
    with pytest.raises(InvalidDocumentError):
        clean_file_name("..")
