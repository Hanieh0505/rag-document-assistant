"""Connects all modules. The web interface, the evaluation and the tests use this class."""
import hashlib
import threading
import uuid

from .api_writers import ApiWriter, create_api_writer
from .chunking import chunk_document
from .config import Settings
from .embeddings import Embedder, create_embedder
from .evidence import gather_evidence
from .generation import abstain, write_answer
from .ingestion import InvalidDocumentError, clean_file_name, extract_document
from .models import Answer, Chunk
from .reranking import Reranker, create_reranker
from .storage import Storage, WorkspaceStore

DEMO_WORKSPACE = "demo"


class DuplicateDocumentError(InvalidDocumentError):
    pass


class DocumentNotFoundError(LookupError):
    pass


class DocumentAssistant:
    def __init__(self, settings: Settings, embedder: Embedder | None = None,
                 reranker: Reranker | None = None, api_writer: ApiWriter | None = None):
        self.settings = settings
        self.storage = Storage(settings.data_folder)
        self.embedder, self.reranker, self.notice = embedder, reranker, ""
        if embedder is None:
            self.embedder, embedder_notice = create_embedder(settings)
            self.reranker, reranker_notice = create_reranker(settings)
            self.notice = " ".join(filter(None, [embedder_notice, reranker_notice]))
        self.api_writer = api_writer
        if api_writer is None:
            self.api_writer, writer_notice = create_api_writer(settings)
            self.notice = " ".join(filter(None, [self.notice, writer_notice]))
        self._write_lock = threading.Lock()  # one index change at a time

    # ---------- documents ----------

    def add_document(self, workspace_id: str, file_name: str, content: bytes, is_sample: bool = False) -> dict:
        store = self.storage.open_workspace(workspace_id)
        file_name = clean_file_name(file_name)
        content_hash = hashlib.sha256(content).hexdigest()
        extracted = extract_document(file_name, content, self.settings.max_upload_bytes, self.settings.max_pdf_pages)
        with self._write_lock:
            same_content = store.find_by_hash(content_hash)
            if same_content:
                raise DuplicateDocumentError(f"This document is already indexed as '{same_content['file_name']}'.")
            if store.find_by_name(file_name):
                raise DuplicateDocumentError(
                    f"A different document named '{file_name}' already exists. Delete it first to replace it.")
            document = {
                "document_id": uuid.uuid4().hex, "file_name": file_name, "content_hash": content_hash,
                "size_bytes": len(content), "page_count": extracted.page_count, "is_sample": int(is_sample),
            }
            path = store.upload_path(document)
            path.write_bytes(content)
            try:
                self._index(store, document, chunk_document(extracted.blocks))
            except Exception:
                path.unlink(missing_ok=True)
                raise
        return store.get_document(document["document_id"])

    def reindex_document(self, workspace_id: str, document_id: str) -> dict:
        """Read the stored original file again and replace its passages and vectors."""
        store = self.storage.open_workspace(workspace_id)
        with self._write_lock:
            document = self._require_document(store, document_id)
            path = store.upload_path(document)
            if not path.exists():
                raise InvalidDocumentError("The original file is missing. Delete this document and upload it again.")
            extracted = extract_document(document["file_name"], path.read_bytes(),
                                         self.settings.max_upload_bytes, self.settings.max_pdf_pages)
            document["page_count"] = extracted.page_count
            self._index(store, document, chunk_document(extracted.blocks))
        return store.get_document(document_id)

    def delete_document(self, workspace_id: str, document_id: str):
        store = self.storage.open_workspace(workspace_id)
        with self._write_lock:
            self._require_document(store, document_id)
            store.delete_document(document_id)

    def list_documents(self, workspace_id: str) -> list[dict]:
        documents = self.storage.open_workspace(workspace_id).list_documents()
        for document in documents:
            document["needs_reindex"] = document["embedder"] != self.embedder.name
        return documents

    def _index(self, store: WorkspaceStore, document: dict, chunks: list[Chunk]):
        # The heading is part of the search text: "Refunds > Annual" explains a short passage.
        embeddings = self.embedder.embed_passages([f"{chunk.section}\n{chunk.text}" for chunk in chunks])
        store.save_document({**document, "embedder": self.embedder.name}, chunks, embeddings)

    @staticmethod
    def _require_document(store: WorkspaceStore, document_id: str) -> dict:
        document = store.get_document(document_id)
        if document is None:
            raise DocumentNotFoundError("This document does not exist in this workspace.")
        return document

    # ---------- questions ----------

    def ask(self, workspace_id: str, question: str) -> Answer:
        store = self.storage.open_workspace(workspace_id)
        question = " ".join(question.split())
        if not store.count_chunks():
            return abstain(question, "This workspace has no documents yet.")
        evidence = gather_evidence(store, self.embedder, question, self.reranker)
        answer = write_answer(question, evidence, self.api_writer)
        answer.evidence = {
            "parts": [{"question": part.question, "decided_by": part.decided_by, "score": round(part.best_score, 3)}
                      for part in evidence.parts],
            "retrieved": [{"file_name": result.chunk.file_name, "section": result.chunk.section,
                           "score": round(result.score, 3), "keyword_rank": result.keyword_rank,
                           "semantic_rank": result.semantic_rank} for result in evidence.results],
        }
        return answer

    # ---------- demo data ----------

    def load_sample_documents(self, workspace_id: str = DEMO_WORKSPACE) -> int:
        """Add the fictional sample documents that are not in the workspace yet."""
        self.storage.create_workspace(workspace_id)
        added = 0
        for path in sorted(self.settings.sample_folder.iterdir()):
            try:
                self.add_document(workspace_id, path.name, path.read_bytes(), is_sample=True)
                added += 1
            except DuplicateDocumentError:
                pass
        return added

    def prepare_demo(self):
        """Fill the demo workspace on the very first start only, so deleted samples stay deleted."""
        if DEMO_WORKSPACE not in self.storage.list_workspaces():
            self.load_sample_documents()
