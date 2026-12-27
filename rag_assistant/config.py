"""Settings. Every value can be overridden in a local .env file."""
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

PROJECT_FOLDER = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    data_folder: Path = PROJECT_FOLDER / "data"
    sample_folder: Path = PROJECT_FOLDER / "sample_data"
    evaluation_files: tuple[Path, ...] = (
        PROJECT_FOLDER / "evaluation" / "questions.json",          # used for tuning
        PROJECT_FOLDER / "evaluation" / "questions_2.json",        # held-out set of version 1, now used for tuning
        PROJECT_FOLDER / "evaluation" / "questions_3.json",        # held-out set of version 2, now used for tuning
        PROJECT_FOLDER / "evaluation" / "holdout_questions.json",  # never used for tuning
    )
    evaluation_results_folder: Path = PROJECT_FOLDER / "evaluation" / "results"

    max_upload_bytes: int = 10 * 1024 * 1024
    max_pdf_pages: int = 500

    embedding_backend: str = "local-model"  # "local-model" or "hashing"
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    reranker: str = "local-model"  # "local-model" or "off"
    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    answer_writer: str = "local"  # "local", "gemini" or "claude"
    gemini_model: str = ""
    claude_model: str = "claude-opus-5-6"
    # repr=False keeps the keys out of logs and error messages.
    gemini_api_key: str = field(default="", repr=False)
    anthropic_api_key: str = field(default="", repr=False)

    @property
    def model_folder(self) -> Path:
        return self.data_folder / "models"


def load_settings(env_file: Path = PROJECT_FOLDER / ".env") -> Settings:
    """Read settings from the .env file only, never from the system environment."""
    values = {name: value.strip() for name, value in dotenv_values(env_file).items() if value and value.strip()}
    defaults = Settings()
    settings = Settings(
        max_upload_bytes=int(values.get("MAX_UPLOAD_MB", 10)) * 1024 * 1024,
        embedding_backend=values.get("EMBEDDING_BACKEND", defaults.embedding_backend),
        reranker=values.get("RERANKER", defaults.reranker),
        answer_writer=values.get("ANSWER_WRITER", defaults.answer_writer),
        gemini_model=values.get("GEMINI_MODEL", "").removeprefix("models/"),
        gemini_api_key=values.get("GEMINI_API_KEY", ""),
        claude_model=values.get("CLAUDE_MODEL", defaults.claude_model),
        anthropic_api_key=values.get("ANTHROPIC_API_KEY", ""),
    )
    if settings.embedding_backend not in ("local-model", "hashing"):
        raise ValueError("EMBEDDING_BACKEND must be 'local-model' or 'hashing'.")
    if settings.reranker not in ("local-model", "off"):
        raise ValueError("RERANKER must be 'local-model' or 'off'.")
    if settings.answer_writer not in ("local", "gemini", "claude"):
        raise ValueError("ANSWER_WRITER must be 'local', 'gemini' or 'claude'.")
    # The name becomes part of a web address, so only simple characters are allowed.
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*|", settings.gemini_model):
        raise ValueError("GEMINI_MODEL may only contain letters, digits, dots and hyphens.")
    return settings
