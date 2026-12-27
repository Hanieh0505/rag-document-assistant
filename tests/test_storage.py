import pytest

from rag_assistant.assistant import DocumentNotFoundError, DuplicateDocumentError
from rag_assistant.storage import WorkspaceNotFoundError

from .conftest import REFUND_POLICY


def test_duplicate_content_and_duplicate_name_are_rejected(assistant):
    assistant.add_document("client-a", "policy.md", REFUND_POLICY)
    with pytest.raises(DuplicateDocumentError, match="already indexed as 'policy.md'"):
        assistant.add_document("client-a", "copy.md", REFUND_POLICY)
    with pytest.raises(DuplicateDocumentError, match="already exists"):
        assistant.add_document("client-a", "POLICY.md", REFUND_POLICY + b"\nMore text.")
    assert len(assistant.list_documents("client-a")) == 1


def test_workspaces_are_isolated(assistant):
    assistant.storage.create_workspace("client-b")
    assistant.add_document("client-a", "policy.md", REFUND_POLICY)
    assistant.add_document("client-b", "other.md", b"# Other\n\nThe office cat is called Miso.\n")
    question = "Within how many days can customers return a lamp?"
    assert "21 days" in assistant.ask("client-a", question).text
    assert not assistant.ask("client-b", question).answered
    assert not assistant.ask("client-a", "What is the office cat called?").answered
    document_id = assistant.list_documents("client-a")[0]["document_id"]
    with pytest.raises(DocumentNotFoundError):
        assistant.delete_document("client-b", document_id)


def test_same_file_may_exist_in_two_workspaces(assistant):
    assistant.storage.create_workspace("client-b")
    for workspace in ("client-a", "client-b"):
        assistant.add_document(workspace, "policy.md", REFUND_POLICY)


@pytest.mark.parametrize("name", ["../client-a", "", "A B", "client-a/../x", "-a", "con", "x" * 41, "a\n"])
def test_unsafe_workspace_names_are_rejected(assistant, name):
    with pytest.raises(ValueError):
        assistant.storage.create_workspace(name)


def test_unknown_workspace(assistant):
    with pytest.raises(WorkspaceNotFoundError):
        assistant.ask("client-z", "Hello?")


def test_delete_removes_file_passages_and_text_from_disk(assistant):
    assistant.add_document("client-a", "keep.md", b"# Keep\n\nThis stays here.\n")
    document = assistant.add_document("client-a", "secret.md", b"# Plan\n\nThe codeword is zanzibarquartz today.\n")
    store = assistant.storage.open_workspace("client-a")
    assert b"zanzibarquartz" in store.database.read_bytes()
    assert assistant.ask("client-a", "What is the codeword?").answered

    assistant.delete_document("client-a", document["document_id"])
    assert not assistant.ask("client-a", "What is the codeword?").answered
    assert store.count_chunks_containing("zanzibarquartz") == 0
    assert not store.upload_path(document).exists()
    assert b"zanzibarquartz" not in store.database.read_bytes()
    assert [d["file_name"] for d in assistant.list_documents("client-a")] == ["keep.md"]


def test_reindex_replaces_passages_without_duplicates(assistant):
    document = assistant.add_document("client-a", "policy.md", REFUND_POLICY)
    store = assistant.storage.open_workspace("client-a")
    store.upload_path(document).write_bytes(REFUND_POLICY.replace(b"21 days", b"45 days"))
    updated = assistant.reindex_document("client-a", document["document_id"])
    assert updated["chunk_count"] == document["chunk_count"] == store.count_chunks()
    answer = assistant.ask("client-a", "Within how many days can customers return a lamp?")
    assert "45 days" in answer.text and "21 days" not in answer.text


def test_failed_reindex_keeps_the_old_index(assistant):
    document = assistant.add_document("client-a", "policy.md", REFUND_POLICY)
    store = assistant.storage.open_workspace("client-a")
    store.upload_path(document).write_bytes(b"")
    with pytest.raises(ValueError):
        assistant.reindex_document("client-a", document["document_id"])
    assert store.count_chunks() == document["chunk_count"]


def test_documents_from_another_embedder_are_marked_for_reindex(assistant):
    assistant.add_document("client-a", "policy.md", REFUND_POLICY)
    assistant.embedder.name = "another-model"
    assert assistant.list_documents("client-a")[0]["needs_reindex"]
    # Keyword search still works until the document is indexed again.
    assert assistant.ask("client-a", "What is the price for SHP-202?").answered


def test_deleted_samples_stay_deleted_after_restart(demo):
    demo.delete_document("demo", demo.list_documents("demo")[0]["document_id"])
    demo.prepare_demo()
    assert len(demo.list_documents("demo")) == 5
    assert demo.load_sample_documents("demo") == 1
