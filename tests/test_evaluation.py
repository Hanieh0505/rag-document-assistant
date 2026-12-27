import json
from collections import Counter

import pytest

from rag_assistant import evaluation
from rag_assistant.config import Settings
from rag_assistant.ingestion import extract_document
from rag_assistant.models import Answer, Citation, Statement, StoredChunk


def chunk(text, section="Refunds", file_name="a.md"):
    return StoredChunk(text=text, kind="paragraph", headings=(section,), page_start=None, page_end=None, file_name=file_name)


EXPECTED = [{"document": "a.md", "section": "Refunds", "text": "30 days"}]


def test_first_hit_rank_needs_document_section_and_text():
    chunks = [chunk("30 days", file_name="b.md"), chunk("30 days", section="Other"), chunk("40 days"), chunk("Within 30 DAYS")]
    assert evaluation.first_hit_rank(chunks, EXPECTED) == 4
    assert evaluation.first_hit_rank(chunks[:3], EXPECTED) is None


def test_points_accept_alternative_wording():
    assert evaluation.share_of_points_found("It costs $5 for two weeks", [["$5"], ["14 days", "two weeks"], ["free"]]) == pytest.approx(2 / 3)


def test_citation_and_support_counts():
    citation = Citation(1, "id", "a.md", "Refunds", None, None, "Refunds are paid within 30 days.")
    answer = Answer("q", True, citations=[citation], statements=[
        Statement("Refunds are paid within 30 days.", [1]),
        Statement("Refunds are paid within 99 days.", [1]),   # cited but not supported
        Statement("Refunds are paid within 30 days.", []),    # no citation
        Statement("Refunds are paid within 30 days.", [7]),   # citation does not exist
    ])
    assert evaluation.count_cited_statements(answer) == 2
    assert evaluation.count_supported_statements(answer) == 1


def test_summary_counts_wrong_and_right_abstention():
    base = {"statements": 1, "cited_statements": 1, "supported_statements": 1}
    hit = {"ranks": {"hybrid": 2}, "passages_retrieved": 1.0, "passages_cited": 1.0}
    summary = evaluation.summarize([
        {**base, **hit, "answerable": True, "answered": True, "points_found": 1.0, "correct": True},
        {**base, **hit, "answerable": True, "answered": False, "points_found": 0.0, "correct": False},
        {**base, "answerable": False, "answered": False, "correct": True},
        {**base, "answerable": False, "answered": True, "correct": False},
    ])
    assert summary["correct_behaviour"] == summary["wrong_abstention"] == summary["correct_abstention"] == 0.5
    assert (summary["retrieval_hit_rate_at_1"], summary["retrieval_hit_rate_at_3"]) == (0.0, 1.0)


def test_question_sets_are_complete_and_expected_texts_exist():
    settings = Settings()
    questions = evaluation.load_questions(settings.evaluation_files)
    categories = Counter(question["category"] for question in questions)
    assert len(questions) >= 30 and len({question["id"] for question in questions}) == len(questions)
    assert set(categories) == {"answerable", "paraphrased", "exact_term", "multi_document", "unanswerable"}
    texts = {path.name: " ".join(f"{' '.join(b.headings)} {b.text}" for b in
                                 extract_document(path.name, path.read_bytes(), 10**7).blocks).lower()
             for path in settings.sample_folder.iterdir()}
    for question in questions:
        assert bool(question["expected_passages"]) == bool(question["expected_points"]) == (question["category"] != "unanswerable")
        for expected in question["expected_passages"]:
            # Only the id is shown on failure, so the held-out questions stay unseen.
            found = expected["text"].lower() in texts[expected["document"]] and expected["section"].lower() in texts[expected["document"]]
            assert found, question["id"]


def test_evaluation_runs_and_writes_report(demo, tmp_path):
    question_file = tmp_path / "questions.json"
    questions = evaluation.load_questions(Settings().evaluation_files[:1])
    question_file.write_text(json.dumps({"questions": [questions[0], questions[18], questions[36]]}), encoding="utf-8")
    result = evaluation.run_evaluation(demo.settings, demo.embedder, question_files=(question_file,))
    assert result["overall"]["question_count"] == 3 and result["document_count"] == 6
    assert result["overall"]["citation_coverage"] == 1.0
    report = evaluation.save_results(result, tmp_path / "out").read_text(encoding="utf-8")
    assert "## Limitations" in report and "Correct abstention" in report
    assert "evaluation" not in demo.storage.list_workspaces()
