"""Tests for the optional Gemini and Claude modes. Every client is fake; nothing uses the network."""
import json
import logging
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from rag_assistant.api_writers import ClaudeWriter, GeminiWriter, create_api_writer
from rag_assistant.assistant import DocumentAssistant
from rag_assistant.config import load_settings
from rag_assistant.generation import WrittenAnswer

FAKE_KEY = "fake-key-for-tests"
QUESTION = "When does planned maintenance take place?"
QUOTE = "Planned maintenance takes place on Sundays between 02:00 and 05:00"
GOOD_ANSWER = {"can_answer": True, "complete": True, "statements": [
    {"text": "Maintenance is planned for Sundays, 02:00 to 05:00.", "sources": [{"number": 1, "quote": QUOTE}]}]}


class FakeGemini:
    """Answers like the Gemini web service, without a network."""

    def __init__(self, answer=None, status=200, body=None, error=None):
        self.answer, self.status, self.body, self.error = answer, status, body, error
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.error:
            raise self.error
        body = self.body
        if body is None:
            body = {"candidates": [{"finishReason": "STOP", "content": {"parts": [
                {"text": "hidden reasoning", "thought": True}, {"text": json.dumps(self.answer)}]}}]}
        return httpx.Response(self.status, json=body)


def gemini_assistant(demo, fake):
    settings = replace(demo.settings, answer_writer="gemini", gemini_api_key=FAKE_KEY, gemini_model="gemini-test")
    writer = GeminiWriter(settings, httpx.Client(transport=httpx.MockTransport(fake)))
    return DocumentAssistant(settings, demo.embedder, api_writer=writer)


# ---------- answers ----------

def test_gemini_answer_has_checked_citations_and_quotes(demo):
    answer = gemini_assistant(demo, FakeGemini(GOOD_ANSWER)).ask("demo", QUESTION)
    assert answer.answered and answer.writer == "gemini" and not answer.notice
    assert answer.statements[0].citation_numbers == [1] and answer.statements[0].quotes == [QUOTE]
    assert answer.citations[0].file_name == "service_level_agreement.txt" and QUOTE in answer.citations[0].passage


@pytest.mark.parametrize("statement", [
    {"text": "Maintenance is on Fridays at 11:00.", "sources": [{"number": 1, "quote": "takes place on Fridays at 11:00"}]},
    {"text": "Maintenance is on Sundays at 11:45.", "sources": [{"number": 1, "quote": QUOTE}]},
    {"text": "Maintenance is on Sundays.", "sources": [{"number": 99, "quote": QUOTE}]},
    {"text": "Maintenance is on Sundays.", "sources": []},
    {"text": "Staff receive free lunch and parking.", "sources": [{"number": 1, "quote": QUOTE}]},
], ids=["invented quote", "invented number", "unknown source", "no source", "unrelated claim"])
def test_unsupported_statements_are_removed(demo, statement):
    only_bad = {"can_answer": True, "complete": True, "statements": [statement]}
    assert not gemini_assistant(demo, FakeGemini(only_bad)).ask("demo", QUESTION).answered
    mixed = {**only_bad, "statements": [statement, *GOOD_ANSWER["statements"]]}
    answer = gemini_assistant(demo, FakeGemini(mixed)).ask("demo", QUESTION)
    assert len(answer.statements) == 1 and "removed" in answer.reason


def test_gemini_can_abstain_and_can_answer_in_part(demo):
    nothing = {"can_answer": False, "complete": False, "statements": []}
    answer = gemini_assistant(demo, FakeGemini(nothing)).ask("demo", QUESTION)
    assert not answer.answered and answer.writer == "gemini" and not answer.citations
    partly = gemini_assistant(demo, FakeGemini({**GOOD_ANSWER, "complete": False})).ask("demo", QUESTION)
    assert partly.answered and "part of the question" in partly.reason


# ---------- what is sent ----------

def test_only_question_and_few_passages_are_sent(demo):
    fake = FakeGemini(GOOD_ANSWER)
    gemini_assistant(demo, fake).ask("demo", QUESTION)
    request, = fake.requests
    assert request.url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    assert request.headers["x-goog-api-key"] == FAKE_KEY and FAKE_KEY not in str(request.url)
    body = json.loads(request.content)
    message = json.loads(body["contents"][0]["parts"][0]["text"])
    assert set(message) == {"question", "sources"} and message["question"] == QUESTION
    assert 1 <= len(message["sources"]) <= 6
    assert all(set(source) == {"number", "section", "text"} for source in message["sources"])
    sent = request.content.decode()
    assert FAKE_KEY not in sent and "service_level_agreement.txt" not in sent and "demo" not in message


def test_nothing_is_sent_when_our_own_checks_abstain(demo):
    fake = FakeGemini(GOOD_ANSWER)
    assistant = gemini_assistant(demo, fake)
    for question in ("Is Quillhaven Desk HIPAA compliant?", "What does error QH-999 mean?", "banana bread recipe"):
        assert not assistant.ask("demo", question).answered
    assert fake.requests == []


# ---------- safe fallback ----------

FAILURES = {
    "quota": (FakeGemini(status=429, body={"error": {"status": "RESOURCE_EXHAUSTED"}}), "quota"),
    "bad key": (FakeGemini(status=400, body={"error": {"message": "API key not valid.", "status": "INVALID_ARGUMENT"}}), "key"),
    "forbidden": (FakeGemini(status=403, body={"error": {"message": FAKE_KEY}}), "key"),
    "unknown model": (FakeGemini(status=404, body={}), "model"),
    "overload": (FakeGemini(status=503, body={}), "not available right now (error 503)"),
    "network": (FakeGemini(error=httpx.ConnectError(FAKE_KEY)), "not available"),
    "timeout": (FakeGemini(error=httpx.ReadTimeout("slow")), "no reply within 60 seconds"),
    "blocked": (FakeGemini(body={"promptFeedback": {"blockReason": "SAFETY"}}), "usable answer"),
    "cut off": (FakeGemini(body={"candidates": [{"finishReason": "MAX_TOKENS", "content": {"parts": [{"text": "{"}]}}]}), "usable answer"),
    "wrong format": (FakeGemini({"something": "else"}), "usable answer"),
}


@pytest.mark.parametrize("fake, words", FAILURES.values(), ids=FAILURES)
def test_failure_uses_local_mode_with_notice_and_without_leaks(demo, caplog, fake, words):
    caplog.set_level(logging.DEBUG)
    answer = gemini_assistant(demo, fake).ask("demo", QUESTION)
    local = demo.ask("demo", QUESTION)
    assert answer.answered and answer.writer == "local" and answer.text == local.text
    assert words in answer.notice and "local mode" in answer.notice
    assert FAKE_KEY not in caplog.text + repr(answer)
    assert QUOTE not in caplog.text and QUESTION not in caplog.text
    assert len(fake.requests) == 1  # one question never causes more than one request


def test_after_quota_error_gemini_is_paused(demo):
    fake = FakeGemini(status=429, body={})
    assistant = gemini_assistant(demo, fake)
    assert "quota" in assistant.ask("demo", QUESTION).notice
    assert "quota" in assistant.ask("demo", "How long is the free trial?").notice
    assert len(fake.requests) == 1


def test_failure_does_not_weaken_local_abstention(demo):
    """A question that is only good enough to send must not get a weak local answer afterwards."""
    question = "Which bank account number should customers use?"
    assert not demo.ask("demo", question).answered
    fake = FakeGemini(status=503, body={})
    answer = gemini_assistant(demo, fake).ask("demo", question)
    assert len(fake.requests) == 1 and not answer.answered and "not available" in answer.notice


# ---------- settings ----------

@pytest.mark.parametrize("lines, missing", [
    ("ANSWER_WRITER=gemini\n", "GEMINI_API_KEY"),
    (f"ANSWER_WRITER=gemini\nGEMINI_API_KEY={FAKE_KEY}\n", "GEMINI_MODEL"),
])
def test_missing_settings_give_notice_and_local_mode(tmp_path, monkeypatch, lines, missing):
    monkeypatch.setenv("GEMINI_API_KEY", "from-system")
    monkeypatch.setenv("GEMINI_MODEL", "from-system")
    env_file = tmp_path / ".env"
    env_file.write_text(lines)
    writer, notice = create_api_writer(load_settings(env_file))
    assert writer is None and missing in notice and "local mode" in notice and FAKE_KEY not in notice


def test_local_mode_is_default_even_when_a_key_exists(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text(f"GEMINI_API_KEY={FAKE_KEY}\nGEMINI_MODEL=gemini-test\n")
    settings = load_settings(env_file)
    assert settings.answer_writer == "local" and FAKE_KEY not in repr(settings)
    assert create_api_writer(settings) == (None, "")


def test_model_name_cannot_change_the_address(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_MODEL=../../evil?x=\n")
    with pytest.raises(ValueError, match="GEMINI_MODEL"):
        load_settings(env_file)


def test_example_file_has_empty_placeholders():
    from rag_assistant.config import PROJECT_FOLDER
    lines = (PROJECT_FOLDER / ".env.example").read_text(encoding="utf-8").splitlines()
    assert {"GEMINI_API_KEY=", "GEMINI_MODEL=", "ANTHROPIC_API_KEY=", "ANSWER_WRITER=local"} <= set(lines)


# ---------- Claude uses the same checks ----------

def test_claude_mode_with_fake_client(demo):
    def parse(**request):
        return SimpleNamespace(stop_reason=stop_reason, parsed_output=WrittenAnswer(**GOOD_ANSWER))

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(parse=parse)))
    settings = replace(demo.settings, answer_writer="claude")
    assistant = DocumentAssistant(settings, demo.embedder, api_writer=ClaudeWriter(settings, client))
    stop_reason = "end_turn"
    assert assistant.ask("demo", QUESTION).writer == "claude"
    stop_reason = "refusal"
    answer = assistant.ask("demo", QUESTION)
    assert answer.writer == "local" and "usable answer" in answer.notice
