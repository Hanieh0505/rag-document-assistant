import pytest

from rag_assistant.config import load_settings
from rag_assistant.generation import is_supported


def test_answer_has_citation_with_document_page_section_and_passage(demo):
    answer = demo.ask("demo", "How much does the Growth plan cost per month?")
    assert answer.answered and "$49" in answer.text
    citation = answer.citations[0]
    assert (citation.file_name, citation.page_start) == ("pricing_guide_2026.pdf", 1)
    assert citation.section.endswith("Plans") and "$49" in citation.passage


def test_every_statement_is_cited_and_quoted_from_its_passage(demo):
    answer = demo.ask("demo", "When does planned maintenance take place?")
    passages = {citation.number: citation.passage for citation in answer.citations}
    for statement in answer.statements:
        assert statement.citation_numbers
        assert all(statement.text in passages[number] for number in statement.citation_numbers)


def test_question_with_two_parts_cites_two_documents(demo):
    answer = demo.ask("demo", "What is the API limit on Growth, and what should I do when I get QH-429?")
    assert "600 requests" in answer.text
    assert {citation.file_name for citation in answer.citations} == {"product_policy.md", "support_faq.md"}


def test_procedure_is_returned_with_all_steps(demo):
    answer = demo.ask("demo", "How do I connect a mailbox?")
    assert all(f"{number}. " in answer.text for number in (1, 2, 3, 4))


@pytest.mark.parametrize("question", [
    "What is the capital of France?",                 # unrelated topic
    "Is Quillhaven Desk HIPAA compliant?",            # unknown name, similar topic
    "What does error QH-999 mean?",                   # unknown code, similar codes exist
    "Does the mobile app work offline?",              # known topic, missing detail
])
def test_abstains_when_documents_do_not_contain_the_answer(demo, question):
    answer = demo.ask("demo", question)
    assert not answer.answered
    assert answer.reason and not answer.statements and not answer.citations


def test_abstains_in_empty_workspace(assistant):
    assert not assistant.ask("client-a", "How long is the free trial?").answered


def test_support_check():
    passages = ["Refunds are paid within 7 business days of approval."]
    assert is_supported("Refunds are paid within 7 business days.", passages)
    assert not is_supported("Refunds are paid within 9 business days.", passages)
    assert not is_supported("Staff receive free lunch and parking.", passages)


def test_api_key_comes_only_from_env_file_and_is_never_shown(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-system")
    assert load_settings(tmp_path / "missing.env").anthropic_api_key == ""
    env_file = tmp_path / ".env"
    env_file.write_text("ANTHROPIC_API_KEY=test-placeholder\n")
    settings = load_settings(env_file)
    assert settings.anthropic_api_key == "test-placeholder"
    assert "test-placeholder" not in repr(settings)
