"""Local storage. Every workspace (tenant) has its own folder and its own database.

    data/workspaces/<workspace id>/index.db      documents, passages, vectors, keyword index
    data/workspaces/<workspace id>/uploads/      the original files

There is no shared table with a tenant column, so a forgotten filter in a query
cannot return another client's passages.
"""
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .models import Chunk, StoredChunk

WORKSPACE_ID = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,38}[a-z0-9])?")
WINDOWS_RESERVED = re.compile(r"con|prn|aux|nul|com\d|lpt\d")

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    file_name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    content_hash TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL,
    page_count INTEGER,
    chunk_count INTEGER NOT NULL,
    embedder TEXT NOT NULL,
    is_sample INTEGER NOT NULL,
    indexed_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
    document_id TEXT NOT NULL REFERENCES documents(document_id),
    text TEXT NOT NULL,
    kind TEXT NOT NULL,
    headings TEXT NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    embedding BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_by_document ON chunks(document_id);
CREATE VIRTUAL TABLE IF NOT EXISTS keyword_index USING fts5(headings, text, tokenize='porter unicode61');
"""
CHUNK_QUERY = "SELECT chunks.*, documents.file_name FROM chunks JOIN documents USING (document_id)"


class WorkspaceNotFoundError(LookupError):
    pass


class WorkspaceStore:
    """All stored data of one workspace."""

    def __init__(self, folder: Path):
        self.uploads = folder / "uploads"
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.database = folder / "index.db"
        with self._connect() as connection:
            connection.executescript(SCHEMA)
            # Overwrite deleted text in the keyword index instead of only marking it as deleted.
            connection.execute("INSERT INTO keyword_index(keyword_index, rank) VALUES ('secure-delete', 1)")

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(self.database, timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA secure_delete = ON")  # overwrite deleted rows with zeros
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    # ---------- documents ----------

    def list_documents(self) -> list[dict]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM documents ORDER BY file_name").fetchall()
        return [dict(row) for row in rows]

    def get_document(self, document_id: str) -> dict | None:
        return self._find_document("document_id", document_id)

    def find_by_hash(self, content_hash: str) -> dict | None:
        return self._find_document("content_hash", content_hash)

    def find_by_name(self, file_name: str) -> dict | None:
        return self._find_document("file_name", file_name)

    def _find_document(self, column: str, value: str) -> dict | None:
        with self._connect() as connection:
            row = connection.execute(f"SELECT * FROM documents WHERE {column} = ?", (value,)).fetchone()
        return dict(row) if row else None

    def upload_path(self, document: dict) -> Path:
        return self.uploads / (document["document_id"] + Path(document["file_name"]).suffix.lower())

    def save_document(self, document: dict, chunks: list[Chunk], embeddings: np.ndarray):
        """Insert a document, or replace the whole index of an existing one, in one transaction."""
        document = {**document, "chunk_count": len(chunks),
                    "indexed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        with self._connect() as connection:
            self._delete_rows(connection, document["document_id"])
            connection.execute(
                """INSERT INTO documents VALUES (:document_id, :file_name, :content_hash, :size_bytes,
                   :page_count, :chunk_count, :embedder, :is_sample, :indexed_at)""", document)
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                headings = "\n".join(chunk.headings)
                chunk_id = connection.execute(
                    """INSERT INTO chunks (document_id, text, kind, headings, page_start, page_end, embedding)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (document["document_id"], chunk.text, chunk.kind, headings,
                     chunk.page_start, chunk.page_end, embedding.astype(np.float32).tobytes()),
                ).lastrowid
                connection.execute("INSERT INTO keyword_index(rowid, headings, text) VALUES (?, ?, ?)",
                                   (chunk_id, headings, chunk.text))

    def delete_document(self, document_id: str) -> bool:
        """Remove the original file, all passages, all vectors and all keyword entries."""
        document = self.get_document(document_id)
        if document is None:
            return False
        self.upload_path(document).unlink(missing_ok=True)
        with self._connect() as connection:
            self._delete_rows(connection, document_id)
        return True

    @staticmethod
    def _delete_rows(connection: sqlite3.Connection, document_id: str):
        connection.execute(
            "DELETE FROM keyword_index WHERE rowid IN (SELECT chunk_id FROM chunks WHERE document_id = ?)",
            (document_id,))
        connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
        connection.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))

    # ---------- search ----------

    def keyword_search(self, terms: list[str], limit: int) -> list[int]:
        """Chunk ids ordered by BM25. A term like QH-429 is searched as an exact phrase."""
        if not terms:
            return []
        query = " OR ".join(quote_term(term) for term in terms)
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT rowid FROM keyword_index WHERE keyword_index MATCH ?
                   ORDER BY bm25(keyword_index, 1.5, 1.0), rowid LIMIT ?""", (query, limit)).fetchall()
        return [row["rowid"] for row in rows]

    def count_chunks_containing(self, term: str) -> int:
        with self._connect() as connection:
            return connection.execute("SELECT count(*) FROM keyword_index WHERE keyword_index MATCH ?",
                                      (quote_term(term),)).fetchone()[0]

    def count_chunks(self) -> int:
        with self._connect() as connection:
            return connection.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def load_embeddings(self, embedder: str) -> tuple[list[int], np.ndarray]:
        """Vectors made by the given embedder. Vectors of other embedders are not comparable."""
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT chunk_id, embedding FROM chunks JOIN documents USING (document_id)
                   WHERE embedder = ? ORDER BY chunk_id""", (embedder,)).fetchall()
        if not rows:
            return [], np.empty((0, 0), dtype=np.float32)
        return ([row["chunk_id"] for row in rows],
                np.frombuffer(b"".join(row["embedding"] for row in rows), dtype=np.float32).reshape(len(rows), -1))

    def load_chunks(self, chunk_ids: list[int]) -> dict[int, StoredChunk]:
        marks = ",".join("?" * len(chunk_ids))
        return {chunk.chunk_id: chunk for chunk in
                self._read_chunks(f"{CHUNK_QUERY} WHERE chunk_id IN ({marks})", chunk_ids)}

    def chunks_of_document(self, document_id: str) -> list[StoredChunk]:
        return self._read_chunks(f"{CHUNK_QUERY} WHERE document_id = ? ORDER BY chunk_id", [document_id])

    def _read_chunks(self, query: str, values: list) -> list[StoredChunk]:
        with self._connect() as connection:
            rows = connection.execute(query, values).fetchall()
        return [StoredChunk(
            text=row["text"], kind=row["kind"],
            headings=tuple(row["headings"].split("\n")) if row["headings"] else (),
            page_start=row["page_start"], page_end=row["page_end"],
            chunk_id=row["chunk_id"], document_id=row["document_id"], file_name=row["file_name"],
        ) for row in rows]


def quote_term(term: str) -> str:
    return '"' + term.replace('"', '""') + '"'


class Storage:
    """Creates and opens workspaces."""

    def __init__(self, data_folder: Path):
        self.folder = data_folder / "workspaces"

    def list_workspaces(self) -> list[str]:
        if not self.folder.exists():
            return []
        return sorted(path.name for path in self.folder.iterdir() if (path / "index.db").exists())

    def create_workspace(self, workspace_id: str) -> WorkspaceStore:
        return WorkspaceStore(self._folder_of(workspace_id))

    def open_workspace(self, workspace_id: str) -> WorkspaceStore:
        folder = self._folder_of(workspace_id)
        if not (folder / "index.db").exists():
            raise WorkspaceNotFoundError("This workspace does not exist.")
        return WorkspaceStore(folder)

    def _folder_of(self, workspace_id: str) -> Path:
        # The strict pattern also prevents paths such as "../other-client".
        if not WORKSPACE_ID.fullmatch(workspace_id) or WINDOWS_RESERVED.fullmatch(workspace_id):
            raise ValueError("Use 1 to 40 lowercase letters, digits or hyphens for the workspace name.")
        return self.folder / workspace_id
