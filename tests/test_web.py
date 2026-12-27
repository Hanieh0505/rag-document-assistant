import shutil
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from rag_assistant.assistant import DocumentAssistant
from rag_assistant.embeddings import HashingEmbedder
from rag_assistant.web import create_app

from .conftest import REFUND_POLICY

DOCUMENTS = "/api/workspaces/shop/documents"


@pytest.fixture
def client(settings, indexed_demo_folder):
    shutil.copytree(indexed_demo_folder, settings.data_folder)
    small_limit = replace(settings, max_upload_bytes=200_000)
    with TestClient(create_app(DocumentAssistant(small_limit, HashingEmbedder()))) as client:
        client.post("/api/workspaces", json={"workspace_id": "shop"})
        yield client


def upload(client, *files):
    return client.post(DOCUMENTS, files=[("files", file) for file in files])


def test_page_and_status(client):
    page = client.get("/")
    assert page.status_code == 200 and "Fictional sample data" in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    status = client.get("/api/status").json()
    assert status["workspaces"] == ["demo", "shop"]
    assert not any("key" in name for name in status)


def test_upload_ask_reindex_and_delete(client):
    results = upload(client, ("policy.md", REFUND_POLICY), ("empty.txt", b""), ("bad.pdf", b"%PDF-1.4 broken")).json()
    assert [result["ok"] for result in results] == [True, False, False]
    document = client.get(DOCUMENTS).json()[0]
    question = {"question": "Within how many days can customers return a lamp?"}
    answer = client.post("/api/workspaces/shop/questions", json=question).json()
    assert answer["answered"] and answer["citations"][0]["file_name"] == "policy.md"

    assert client.post(f"{DOCUMENTS}/{document['document_id']}/reindex").status_code == 200
    assert client.delete(f"{DOCUMENTS}/{document['document_id']}").status_code == 204
    assert client.delete(f"{DOCUMENTS}/{document['document_id']}").status_code == 404
    answer = client.post("/api/workspaces/shop/questions", json=question).json()
    assert not answer["answered"] and "do not contain the answer" in answer["not_found_message"]


def test_duplicate_and_oversized_uploads(client):
    results = upload(client, ("a.md", REFUND_POLICY), ("b.md", REFUND_POLICY), ("big.txt", b"a " * 150_000)).json()
    assert [result["ok"] for result in results] == [True, False, False]
    assert "already indexed" in results[1]["message"] and "larger than" in results[2]["message"]


def test_invalid_requests(client):
    assert client.post("/api/workspaces", json={"workspace_id": "../demo"}).status_code == 400
    assert client.post("/api/workspaces", json={"workspace_id": "shop"}).status_code == 409
    assert client.get("/api/workspaces/nobody/documents").status_code == 404
    assert client.post("/api/workspaces/shop/questions", json={"question": ""}).status_code == 422


def test_other_websites_cannot_change_data(client):
    response = client.post("/api/workspaces", json={"workspace_id": "evil"}, headers={"Origin": "https://evil.example"})
    assert response.status_code == 403
    assert client.get("/api/status", headers={"Host": "evil.example"}).status_code == 400


def test_evaluation_result_is_missing_before_first_run(client):
    assert client.get("/api/evaluation").status_code == 404
