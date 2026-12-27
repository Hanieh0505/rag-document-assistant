"""Measure retrieval and local answer quality with a fixed question set. See comparison.py for Gemini.

The evaluation always indexes its documents into a new temporary folder. Uploads and
deletions in the web app therefore cannot change the result.
"""
import json
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from .assistant import DocumentAssistant
from .config import Settings
from .embeddings import Embedder
from .evidence import Evidence, gather_evidence
from .generation import is_supported, write_local_answer
from .models import Answer, StoredChunk
from .reranking import Reranker
from .retrieval import search, semantic_similarities
from .text_tools import STOP_WORDS, words

WORKSPACE = "evaluation"
SEARCH_DEPTH = 6

LIMITATIONS = [
    "The question set is small, so one question changes a group result by several percentage points.",
    "The demo documents and questions were written by an AI assistant, not by real users, whose questions are messier.",
    "The local writer quotes the documents word for word, so a high support score is expected. "
    "It shows that quotes and citations match, not that the best passage was chosen.",
    "Statement support is checked by comparing words and numbers. It does not understand meaning.",
    "Answer correctness is checked by searching for expected wording, not by human review.",
]


def load_questions(paths: tuple[Path, ...]) -> list[dict]:
    return [question for path in paths for question in json.loads(path.read_text(encoding="utf-8"))["questions"]]


# ---------- metrics for one question ----------

def matches_expected(chunk: StoredChunk, expected: dict) -> bool:
    """The right document, the right section and the expected words."""
    return (chunk.file_name == expected["document"]
            and expected["section"].lower() in chunk.section.lower()
            and expected["text"].lower() in chunk.text.lower())


def first_hit_rank(chunks: list[StoredChunk], expected_passages: list[dict]) -> int | None:
    for rank, chunk in enumerate(chunks, start=1):
        if any(matches_expected(chunk, expected) for expected in expected_passages):
            return rank
    return None


def share_of_passages_found(chunks: list[StoredChunk], expected_passages: list[dict]) -> float:
    found = [any(matches_expected(chunk, expected) for chunk in chunks) for expected in expected_passages]
    return sum(found) / len(found)


def share_of_points_found(answer_text: str, expected_points: list[list[str]]) -> float:
    text = answer_text.lower()
    found = [any(wording.lower() in text for wording in point) for point in expected_points]
    return sum(found) / len(found)


def count_cited_statements(answer: Answer) -> int:
    valid_numbers = {citation.number for citation in answer.citations}
    return sum(1 for statement in answer.statements
               if statement.citation_numbers and set(statement.citation_numbers) <= valid_numbers)


def count_supported_statements(answer: Answer) -> int:
    passages = {citation.number: f"{citation.section}\n{citation.passage}" for citation in answer.citations}
    return sum(1 for statement in answer.statements
               if is_supported(statement.text, [passages[n] for n in statement.citation_numbers if n in passages]))


# ---------- the whole set ----------

def run_evaluation(settings: Settings, embedder: Embedder,
                   reranker: Reranker | None = None,
                   question_files: tuple[Path, ...] | None = None, documents_folder: Path | None = None) -> dict:
    question_files = question_files or settings.evaluation_files
    documents_folder = documents_folder or settings.sample_folder
    questions = load_questions(question_files)
    with tempfile.TemporaryDirectory(prefix="rag-evaluation-") as folder:
        temporary_settings = replace(settings, data_folder=Path(folder), sample_folder=documents_folder)
        assistant = DocumentAssistant(temporary_settings, embedder, reranker=reranker)
        assistant.load_sample_documents(WORKSPACE)
        rows = [evaluate_question(assistant, question) for question in questions]
        documents = assistant.list_documents(WORKSPACE)

    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "question_files": [path.name for path in question_files],
        "embedder": embedder.name,
        "reranker": reranker.name if reranker else "none",
        "answer_writer": "local",
        "document_count": len(documents),
        "chunk_count": sum(document["chunk_count"] for document in documents),
        "overall": summarize(rows),
        "by_split": group_summaries(rows, "split"),
        "by_category": group_summaries(rows, "category"),
        "search_comparison": compare_search_methods(rows),
        "limitations": LIMITATIONS,
        "questions": rows,
    }


def evaluate_question(assistant: DocumentAssistant, question: dict) -> dict:
    store = assistant.storage.open_workspace(WORKSPACE)
    evidence = gather_evidence(store, assistant.embedder, question["question"], assistant.reranker)
    answer = write_local_answer(question["question"], evidence)
    return {**measure_answer(question, evidence, answer), **measure_retrieval(assistant, question, evidence)}


def measure_answer(question: dict, evidence: Evidence, answer: Answer) -> dict:
    expected = question["expected_passages"]
    row = {
        "id": question["id"], "split": question["split"], "category": question["category"],
        "question": question["question"], "answerable": bool(expected), "answered": answer.answered,
        "writer": answer.writer, "answer": answer.text, "reason": answer.reason,
        "citations": [f"{c.file_name}, {c.section}" for c in answer.citations],
        "statements": len(answer.statements),
        "cited_statements": count_cited_statements(answer),
        "supported_statements": count_supported_statements(answer),
    }
    if not expected:
        row["correct"] = not answer.answered
        return row
    cited_ids = {(citation.document_id, citation.passage) for citation in answer.citations}
    cited = [result.chunk for result in evidence.results
             if (result.chunk.document_id, result.chunk.text) in cited_ids]
    row["passages_cited"] = share_of_passages_found(cited, expected)
    row["points_found"] = share_of_points_found(answer.text, question["expected_points"]) if answer.answered else 0.0
    row["correct"] = row["points_found"] == 1.0
    return row


def measure_retrieval(assistant: DocumentAssistant, question: dict, evidence: Evidence) -> dict:
    text, expected = question["question"], question["expected_passages"]
    if not expected:
        return {}
    store = assistant.storage.open_workspace(WORKSPACE)
    hybrid = [result.chunk for result in search(store, assistant.embedder, text, SEARCH_DEPTH)]
    return {"ranks": {"hybrid": first_hit_rank(hybrid, expected), **single_method_ranks(assistant, store, text, expected)},
            "passages_retrieved": share_of_passages_found([result.chunk for result in evidence.results], expected)}


def single_method_ranks(assistant: DocumentAssistant, store, question: str, expected: list[dict]) -> dict:
    """What keyword search or semantic search would find without the other one."""
    search_words = [word for word in words(question) if word not in STOP_WORDS]
    keyword_ids = store.keyword_search(search_words, SEARCH_DEPTH)
    similarities = semantic_similarities(store, assistant.embedder, question)
    semantic_ids = sorted(similarities, key=lambda chunk_id: -similarities[chunk_id])[:SEARCH_DEPTH]
    ranks = {}
    for name, chunk_ids in (("keyword", keyword_ids), ("semantic", semantic_ids)):
        chunks = store.load_chunks(chunk_ids)
        ranks[name] = first_hit_rank([chunks[chunk_id] for chunk_id in chunk_ids], expected)
    return ranks


def average(values: list[float]) -> float | None:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None


def hit_rate(rows: list[dict], method: str, depth: int) -> float | None:
    return average((row["ranks"][method] or 99) <= depth for row in rows)


def summarize(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row["answerable"]]
    unanswerable = [row for row in rows if not row["answerable"]]
    statements = sum(row["statements"] for row in rows)
    return {
        "question_count": len(rows),
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "correct_behaviour": average(row["correct"] for row in rows),
        "retrieval_hit_rate_at_1": hit_rate(answerable, "hybrid", 1),
        "retrieval_hit_rate_at_3": hit_rate(answerable, "hybrid", 3),
        "all_passages_retrieved": average(row["passages_retrieved"] == 1.0 for row in answerable),
        "expected_passages_cited": average(row["passages_cited"] for row in answerable),
        "citation_coverage": round(sum(row["cited_statements"] for row in rows) / statements, 4) if statements else None,
        "statement_support": round(sum(row["supported_statements"] for row in rows) / statements, 4) if statements else None,
        "answer_points_found": average(row["points_found"] for row in answerable),
        "fully_correct_answers": average(row["correct"] for row in answerable),
        "wrong_abstention": average(not row["answered"] for row in answerable),
        "correct_abstention": average(not row["answered"] for row in unanswerable),
    }


def group_summaries(rows: list[dict], field: str) -> dict:
    return {value: summarize([row for row in rows if row[field] == value])
            for value in dict.fromkeys(row[field] for row in rows)}


def compare_search_methods(rows: list[dict]) -> dict:
    answerable = [row for row in rows if row["answerable"]]
    return {method: {"hit_rate_at_1": hit_rate(answerable, method, 1), "hit_rate_at_3": hit_rate(answerable, method, 3)}
            for method in ("keyword", "semantic", "hybrid")}


# ---------- report ----------

METRIC_NAMES = {
    "correct_behaviour": "Correct behaviour (right answer or right abstention)",
    "retrieval_hit_rate_at_1": "Retrieval hit rate, first result",
    "retrieval_hit_rate_at_3": "Retrieval hit rate, top 3",
    "all_passages_retrieved": "All expected passages retrieved",
    "expected_passages_cited": "Expected passages cited",
    "citation_coverage": "Citation coverage (statements with a citation)",
    "statement_support": "Statement support (automatic check)",
    "answer_points_found": "Expected answer points found",
    "fully_correct_answers": "Fully correct answers",
    "wrong_abstention": "Wrong abstention on answerable questions (lower is better)",
    "correct_abstention": "Correct abstention on unanswerable questions",
}


def percent(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def format_report(result: dict) -> str:
    splits = result["by_split"]
    lines = [
        "# Evaluation report", "",
        f"- Question sets: {', '.join(result['question_files'])} ({result['overall']['question_count']} questions, "
        f"{result['overall']['answerable_count']} answerable, {result['overall']['unanswerable_count']} unanswerable)",
        f"- Documents: {result['document_count']} ({result['chunk_count']} passages)",
        f"- Search model: `{result['embedder']}`", f"- Reranker: `{result['reranker']}`", f"- Answer writer: `{result['answer_writer']}`",
        f"- Created: {result['created_at']}", "",
        *(["`dev` questions were used for tuning. `holdout` questions were written separately, without access "
           "to the code, and were not used for tuning. The `holdout` column is the fairer number.", ""]
          if "holdout" in splits else []),
        "## Results", "",
        "| Metric | All | " + " | ".join(splits) + " |", "|---|" + "---|" * (len(splits) + 1),
    ]
    for key, name in METRIC_NAMES.items():
        values = [result["overall"][key]] + [summary[key] for summary in splits.values()]
        lines.append(f"| {name} | " + " | ".join(percent(value) for value in values) + " |")
    lines += ["", "## Results by question type", "", "| Type | Questions | Correct behaviour | Hit rate, top 3 |", "|---|---|---|---|"]
    for category, summary in result["by_category"].items():
        lines.append(f"| {category.replace('_', ' ')} | {summary['question_count']} | "
                     f"{percent(summary['correct_behaviour'])} | {percent(summary['retrieval_hit_rate_at_3'])} |")
    lines += ["", "## Search method comparison", "", "| Method | Hit rate, first result | Hit rate, top 3 |", "|---|---|---|"]
    for method, rates in result["search_comparison"].items():
        lines.append(f"| {method} | {percent(rates['hit_rate_at_1'])} | {percent(rates['hit_rate_at_3'])} |")
    lines += ["", "## Questions with a wrong result", ""]
    failures = [row for row in result["questions"] if not row["correct"]]
    for row in failures:
        outcome = f"Answered: {row['answer']}" if row["answered"] else f"Abstained: {row['reason']}"
        lines.append(f"- **{row['id']}** ({row['split']}, {row['category'].replace('_', ' ')}): {row['question']}  \n"
                     f"  {' '.join(outcome.split())}")
    if not failures:
        lines.append("None.")
    lines += ["", "## Limitations", ""] + [f"- {text}" for text in result["limitations"]] + [""]
    return "\n".join(lines)


def save_results(result: dict, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "evaluation_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    report = folder / "evaluation_report.md"
    report.write_text(format_report(result), encoding="utf-8")
    return report
