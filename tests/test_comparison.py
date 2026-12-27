import json

import pytest

from rag_assistant import comparison
from rag_assistant.api_writers import ApiUnavailableError
from rag_assistant.config import Settings
from rag_assistant.evaluation import load_questions
from rag_assistant.generation import WrittenAnswer


class FakeWriter:
    name, label, model = "gemini", "Gemini", "gemini-test"

    def __init__(self, failures=()):
        self.calls, self.failures = 0, list(failures)

    def ask(self, question, chunks):
        self.calls += 1
        if self.failures and (failure := self.failures.pop(0)):
            raise failure
        first = " ".join(chunks[0].text.replace(" | ", " ").split()[:12])
        return WrittenAnswer(can_answer=True, complete=True,
                             statements=[{"text": first, "sources": [{"number": 1, "quote": first}]}])


@pytest.fixture
def setup(demo, tmp_path):
    questions = load_questions(Settings().evaluation_files[:1])
    file = tmp_path / "questions.json"
    # Two answerable questions and one that our own checks stop before anything is sent.
    file.write_text(json.dumps({"questions": [questions[0], questions[18], questions[40]]}), encoding="utf-8")
    comparer = comparison.Comparison(demo.settings, demo.embedder, None, file, demo.settings.sample_folder)
    return comparer, tmp_path / "progress.jsonl"


def test_plan_counts_requests_without_sending(setup):
    comparer, _ = setup
    plan = comparer.plan()
    assert (plan["questions"], plan["requests"]) == (3, 2) and plan["input_tokens"] > 100


def test_full_run_compares_both_modes_on_the_same_questions(setup, tmp_path):
    comparer, progress = setup
    writer = FakeWriter()
    result, message = comparer.run(writer, progress, max_requests=5, seconds_between=0)
    assert writer.calls == 2 and result["overall"]["local"]["question_count"] == 3
    assert set(result["overall"]) == {"local", "gemini"} and result["model"] == "gemini-test"
    report = comparison.save_comparison(result, tmp_path / "out").read_text(encoding="utf-8")
    assert "| Metric | local | gemini |" in report


def test_request_limit_and_resume(setup):
    comparer, progress = setup
    first, second = FakeWriter(), FakeWriter()
    result, message = comparer.run(first, progress, max_requests=1, seconds_between=0)
    assert result is None and first.calls == 1 and "1 of 2" in message
    result, _ = comparer.run(second, progress, max_requests=5, seconds_between=0)
    assert result and second.calls == 1  # the saved answer is not requested again


def test_quota_error_stops_the_run_and_is_never_counted_as_an_answer(setup):
    comparer, progress = setup
    writer = FakeWriter([ApiUnavailableError("The Gemini quota is used up.", temporary=False)])
    result, message = comparer.run(writer, progress, max_requests=5, seconds_between=0)
    assert result is None and writer.calls == 1 and "quota" in message


def test_temporary_error_skips_one_question(setup):
    comparer, progress = setup
    writer = FakeWriter([ApiUnavailableError("Gemini is not available.", temporary=True), None])
    result, message = comparer.run(writer, progress, max_requests=5, seconds_between=0)
    assert result is None and writer.calls == 2 and "1 of 2" in message


def test_run_stops_after_two_failures_in_a_row(setup):
    comparer, progress = setup
    comparer.to_send = comparer.to_send * 2  # four requests would be possible
    writer = FakeWriter([ApiUnavailableError("Gemini is not available.", temporary=True)] * 4)
    result, message = comparer.run(writer, progress, max_requests=10, seconds_between=0)
    assert result is None and writer.calls == 2 and "2 request(s) sent" in message
