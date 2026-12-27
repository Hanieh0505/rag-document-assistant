from rag_assistant.retrieval import fuse_ranks, search


def top(assistant, question, workspace="demo"):
    return search(assistant.storage.open_workspace(workspace), assistant.embedder, question)


def test_exact_code_finds_the_right_table_first(demo):
    result = top(demo, "QH-507")[0]
    assert result.chunk.file_name == "support_faq.md" and "QH-507" in result.chunk.text
    assert result.keyword_rank == 1


def test_exact_form_number(demo):
    assert "OPS-112" in top(demo, "Where do we use OPS-112?")[0].chunk.text


def test_hybrid_search_uses_both_methods(demo):
    result = top(demo, "When does planned maintenance take place?")[0]
    assert "PLANNED MAINTENANCE" in result.chunk.section
    assert result.keyword_rank and result.semantic_rank


def test_semantic_part_finds_a_compound_word_that_keyword_search_misses(assistant):
    assistant.add_document("client-a", "a.md", b"# A\n\nThe door bell rings twice.\n\n# B\n\nBread needs flour.\n")
    result = top(assistant, "doorbells", "client-a")[0]
    assert result.keyword_rank is None and "door bell" in result.chunk.text


def test_passage_found_by_both_searches_beats_passage_found_by_one():
    scores = fuse_ranks([[1, 2], [2, 3]])
    assert max(scores, key=scores.get) == 2
    assert fuse_ranks([[7], [7]])[7] == 1.0


def test_special_characters_in_questions_are_safe(demo):
    for question in ('"', "NEAR(a b)", "x' OR 1=1 --", "* ^ :", "headings: secret AND NOT"):
        top(demo, question)
        demo.ask("demo", question)


def test_empty_workspace(assistant):
    assert top(assistant, "anything", "client-a") == []
