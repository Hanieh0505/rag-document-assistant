import pytest

from rag_assistant.assistant import DocumentAssistant
from rag_assistant.config import Settings, load_settings
from rag_assistant.reranking import LocalReranker, create_reranker


class FakeReranker:
    """Gives a high score to texts that contain a chosen phrase."""
    name = "fake"
    confident_score = 0.0
    close_second_margin = 1.5

    def __init__(self, scores: dict[str, float]):
        self.scores = scores
        self.questions = []

    def score(self, question, texts):
        self.questions.append(question)
        return [max([value for phrase, value in self.scores.items() if phrase in text], default=-10.0) for text in texts]


def with_reranker(demo, scores):
    reranker = FakeReranker(scores)
    return DocumentAssistant(demo.settings, demo.embedder, reranker=reranker), reranker


def test_confident_reranker_chooses_the_sentence(demo):
    assistant, _ = with_reranker(demo, {"No payment card is required": 5.0})
    answer = assistant.ask("demo", "How long is the free trial?")
    assert answer.text == "No payment card is required to start a trial."
    assert answer.citations[0].section.endswith("Free Trial")
    assert answer.evidence["parts"][0]["decided_by"] == "reranker"


def test_close_second_is_added_but_a_distant_one_is_not(demo):
    first, second = "free for 14 days", "No payment card"
    close, _ = with_reranker(demo, {first: 5.0, second: 4.0})
    distant, _ = with_reranker(demo, {first: 5.0, second: 1.0})
    assert len(close.ask("demo", "How long is the free trial?").statements) == 2
    assert len(distant.ask("demo", "How long is the free trial?").statements) == 1


def test_unsure_reranker_leaves_the_decision_to_similarity(demo):
    question = "When does planned maintenance take place?"
    assistant, _ = with_reranker(demo, {})
    answer = assistant.ask("demo", question)
    assert answer.text == demo.ask("demo", question).text
    assert answer.evidence["parts"][0]["decided_by"] == "similarity"


def test_unknown_names_still_lead_to_abstention(demo):
    assistant, _ = with_reranker(demo, {"Quillhaven": 9.0})
    assert not assistant.ask("demo", "Is Quillhaven Desk HIPAA compliant?").answered


def test_pronoun_part_is_scored_together_with_the_part_before_it(demo):
    assistant, reranker = with_reranker(demo, {})
    assistant.ask("demo", "Is single sign-on available on Growth, and what does it cost?")
    assert "Is single sign-on available on Growth, what does it cost?" in reranker.questions


def test_missing_model_gives_a_notice_and_the_app_still_works(tmp_path):
    reranker, notice = create_reranker(Settings(data_folder=tmp_path))
    assert reranker is None and "download-model" in notice


def test_reranker_can_be_switched_off(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("RERANKER=off\n")
    assert create_reranker(load_settings(env_file)) == (None, "")
    env_file.write_text("RERANKER=maybe\n")
    with pytest.raises(ValueError, match="RERANKER"):
        load_settings(env_file)


def test_real_model_prefers_the_matching_sentence():
    try:
        reranker = LocalReranker(Settings())
    except Exception:
        pytest.skip("The reranker model is not downloaded.")
    scores = reranker.score("How long is the free trial?", ["The trial is free for 14 days.", "Backups run every 6 hours."])
    assert scores[0] > reranker.confident_score > scores[1]
