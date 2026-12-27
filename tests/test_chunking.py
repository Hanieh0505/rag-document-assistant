from rag_assistant.chunking import MAX_TABLE_OR_LIST_WORDS, OVERLAP_WORDS, TARGET_WORDS, chunk_document
from rag_assistant.models import Block
from rag_assistant.text_tools import split_sentences, word_count


def test_chunks_keep_section_and_page_metadata():
    chunks = chunk_document([
        Block("paragraph", "Apples are red.", ("Fruit", "Apples"), 1),
        Block("paragraph", "Pears are green.", ("Fruit", "Pears"), 2),
    ])
    assert [(c.section, c.page_start, c.page_end) for c in chunks] == [("Fruit > Apples", 1, 1), ("Fruit > Pears", 2, 2)]


def test_prose_over_two_pages_reports_both_pages():
    chunk, = chunk_document([Block("paragraph", "One.", ("A",), 1), Block("paragraph", "Two.", ("A",), 2)])
    assert (chunk.page_start, chunk.page_end) == (1, 2)


def test_long_prose_is_split_between_sentences_with_overlap():
    text = " ".join(f"Sentence number {n} has exactly eight words here." for n in range(80))
    chunks = chunk_document([Block("paragraph", text, ("A",))])
    assert len(chunks) > 2
    assert all(word_count(chunk.text) <= TARGET_WORDS for chunk in chunks)
    for first, second in zip(chunks, chunks[1:]):
        shared = [s for s in split_sentences(second.text) if s in split_sentences(first.text)]
        assert shared and word_count(" ".join(shared)) <= OVERLAP_WORDS


def test_small_table_and_procedure_stay_whole_with_introduction():
    table = Block("table", "Plan | Price\nA | 1\nB | 2", ("Plans",), 1)
    chunk, = chunk_document([Block("paragraph", "Prices are in dollars.", ("Plans",), 1), table])
    assert chunk.text == "Prices are in dollars.\nPlan | Price\nA | 1\nB | 2"
    steps, = chunk_document([Block("list", "1. Open\n2. Close", ("How",))])
    assert steps.text == "1. Open\n2. Close"


def test_large_table_repeats_header_and_never_cuts_a_row():
    rows = [f"Item {n} | A description with some words for item {n}" for n in range(100)]
    chunks = chunk_document([Block("table", "\n".join(["Name | Details"] + rows), ("Items",))])
    assert len(chunks) > 1
    assert all(chunk.text.startswith("Name | Details\n") for chunk in chunks)
    assert [line for chunk in chunks for line in chunk.text.split("\n")[1:]] == rows


def test_large_procedure_is_split_between_steps():
    steps = [f"{n}. Do the thing number {n} and then check the result\n   - with this detail" for n in range(1, 60)]
    chunks = chunk_document([Block("list", "\n".join(steps), ("How",))])
    assert len(chunks) > 1
    assert "\n".join(chunk.text for chunk in chunks) == "\n".join(steps)
    assert all(word_count(chunk.text) <= MAX_TABLE_OR_LIST_WORDS and chunk.text[0].isdigit() for chunk in chunks)


def test_text_without_punctuation_is_still_limited():
    chunks = chunk_document([Block("paragraph", "word " * 1000, ())])
    assert all(word_count(chunk.text) <= TARGET_WORDS for chunk in chunks)
