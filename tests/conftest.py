"""Shared test helpers. Tests use the hashing embedder, so they are fast and need no model file."""
import io
import shutil

import httpx
import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas

from rag_assistant.assistant import DocumentAssistant
from rag_assistant.config import Settings
from rag_assistant.embeddings import HashingEmbedder

REFUND_POLICY = b"""# Store Policy

## Refunds

Customers can return a lamp within 21 days of delivery.

## Shipping

| Region | Price | Code |
|---|---|---|
| North | $5 | SHP-101 |
| South | $9 | SHP-202 |
"""


@pytest.fixture(autouse=True)
def block_real_network(monkeypatch):
    """No test may reach a real API, even when the developer's .env contains a key."""
    def refuse(*_args, **_kwargs):
        raise AssertionError("A test tried to use the real network.")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", refuse)


@pytest.fixture
def settings(tmp_path):
    return Settings(data_folder=tmp_path / "data", evaluation_results_folder=tmp_path / "results")


@pytest.fixture
def assistant(settings):
    assistant = DocumentAssistant(settings, HashingEmbedder())
    assistant.storage.create_workspace("client-a")
    return assistant


@pytest.fixture(scope="session")
def indexed_demo_folder(tmp_path_factory):
    """Index the sample documents once; every test then gets its own copy."""
    folder = tmp_path_factory.mktemp("demo") / "data"
    DocumentAssistant(Settings(data_folder=folder), HashingEmbedder()).prepare_demo()
    return folder


@pytest.fixture
def demo(settings, indexed_demo_folder):
    shutil.copytree(indexed_demo_folder, settings.data_folder)
    return DocumentAssistant(settings, HashingEmbedder())


def make_pdf(pages: list[list[tuple[int, str]]], password: str | None = None) -> bytes:
    """Create a small PDF. Every page is a list of (font size, text) lines."""
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=A4, encrypt=password)
    for lines in pages:
        y = 780
        for size, text in lines:
            canvas.setFont("Helvetica", size)
            canvas.drawString(60, y, text)
            y -= size * 2.4
        canvas.showPage()
    canvas.save()
    return buffer.getvalue()
