"""Web server: a small JSON API and the static page."""
import json
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .assistant import DocumentAssistant, DocumentNotFoundError
from .evaluation import run_evaluation, save_results
from .generation import NOT_FOUND
from .ingestion import InvalidDocumentError
from .storage import WorkspaceNotFoundError

STATIC_FOLDER = Path(__file__).resolve().parent / "static"
MAX_FILES_PER_UPLOAD = 20
SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class WorkspaceRequest(BaseModel):
    workspace_id: str


def create_app(assistant: DocumentAssistant) -> FastAPI:
    settings = assistant.settings
    evaluation_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(_app):
        assistant.prepare_demo()
        yield

    app = FastAPI(title="RAG Document Assistant", lifespan=lifespan)
    # The app has no login, so it only answers on this computer.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])

    @app.middleware("http")
    async def protect_requests(request: Request, call_next):
        """Stop other websites from sending changes to this local app, and limit the request size."""
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD") and origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Requests from other websites are not allowed."}, status_code=403)
        largest_request = settings.max_upload_bytes * MAX_FILES_PER_UPLOAD + 1024 * 1024
        length = request.headers.get("content-length", "0")
        if not length.isdigit() or int(length) > largest_request:
            return JSONResponse({"detail": "The upload is too large."}, status_code=413)
        response = await call_next(request)
        if not request.url.path.startswith("/docs"):
            response.headers.update(SECURITY_HEADERS)
        return response

    @app.exception_handler(WorkspaceNotFoundError)
    @app.exception_handler(DocumentNotFoundError)
    async def not_found(_request, error):
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid_input(_request, error):
        return JSONResponse({"detail": str(error)}, status_code=400)

    # ---------- workspaces ----------

    @app.get("/api/status")
    def status():
        return {
            "workspaces": assistant.storage.list_workspaces(),
            "embedder": assistant.embedder.name,
            "reranker": assistant.reranker.name if assistant.reranker else "none",
            "answer_writer": assistant.api_writer.name if assistant.api_writer else "local",
            "notice": assistant.notice,
            "max_upload_mb": settings.max_upload_bytes / 1024 / 1024,
        }

    @app.post("/api/workspaces", status_code=201)
    def create_workspace(body: WorkspaceRequest):
        if body.workspace_id in assistant.storage.list_workspaces():
            raise HTTPException(409, "A workspace with this name already exists.")
        assistant.storage.create_workspace(body.workspace_id)
        return {"workspace_id": body.workspace_id}

    # ---------- documents ----------

    @app.get("/api/workspaces/{workspace_id}/documents")
    def list_documents(workspace_id: str):
        return assistant.list_documents(workspace_id)

    @app.post("/api/workspaces/{workspace_id}/documents")
    def upload_documents(workspace_id: str, files: list[UploadFile]):
        """Each file succeeds or fails on its own, so one bad file does not block the others."""
        if len(files) > MAX_FILES_PER_UPLOAD:
            raise HTTPException(400, f"Upload at most {MAX_FILES_PER_UPLOAD} files at once.")
        assistant.storage.open_workspace(workspace_id)
        results = []
        for file in files:
            content = file.file.read(settings.max_upload_bytes + 1)
            try:
                document = assistant.add_document(workspace_id, file.filename or "", content)
                results.append({"file_name": document["file_name"], "ok": True,
                                "message": f"Indexed {document['chunk_count']} passage(s)."})
            except InvalidDocumentError as error:
                results.append({"file_name": file.filename, "ok": False, "message": str(error)})
        return results

    @app.post("/api/workspaces/{workspace_id}/samples")
    def load_samples(workspace_id: str):
        assistant.storage.open_workspace(workspace_id)
        return {"added": assistant.load_sample_documents(workspace_id)}

    @app.post("/api/workspaces/{workspace_id}/documents/{document_id}/reindex")
    def reindex_document(workspace_id: str, document_id: str):
        return assistant.reindex_document(workspace_id, document_id)

    @app.delete("/api/workspaces/{workspace_id}/documents/{document_id}", status_code=204)
    def delete_document(workspace_id: str, document_id: str):
        assistant.delete_document(workspace_id, document_id)

    # ---------- questions and evaluation ----------

    @app.post("/api/workspaces/{workspace_id}/questions")
    def ask_question(workspace_id: str, body: QuestionRequest):
        answer = asdict(assistant.ask(workspace_id, body.question))
        answer["not_found_message"] = "" if answer["answered"] else NOT_FOUND
        return answer

    @app.get("/api/evaluation")
    def read_evaluation():
        path = settings.evaluation_results_folder / "evaluation_results.json"
        if not path.exists():
            raise HTTPException(404, "No evaluation has been run yet.")
        return json.loads(path.read_text(encoding="utf-8"))

    @app.post("/api/evaluation")
    def start_evaluation():
        """Always uses the local answer writer, so a click in the browser never causes API costs."""
        if not evaluation_lock.acquire(blocking=False):
            raise HTTPException(409, "An evaluation is already running.")
        try:
            result = run_evaluation(replace(settings, answer_writer="local"), assistant.embedder,
                                    reranker=assistant.reranker)
            save_results(result, settings.evaluation_results_folder)
            return result
        finally:
            evaluation_lock.release()

    @app.get("/")
    def page():
        return FileResponse(STATIC_FOLDER / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_FOLDER), name="static")
    return app
