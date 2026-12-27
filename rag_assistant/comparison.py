"""Compare the local mode with an API mode (Gemini) on the same questions and the same passages.

Every API answer is saved as soon as it arrives. If the free quota runs out, the next run
continues where this one stopped and does not ask the same question again.
"""
import hashlib
import json
import tempfile
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from .api_writers import ANSWER_SCHEMA, SYSTEM_PROMPT, ApiWriter, build_message
from .assistant import DocumentAssistant
from .config import Settings
from .embeddings import Embedder
from .evaluation import METRIC_NAMES, WORKSPACE, group_summaries, load_questions, measure_answer, measure_retrieval, percent, summarize
from .evidence import Evidence, gather_evidence
from .generation import ApiUnavailableError, UnusableAnswerError, WrittenAnswer, check_written_answer, passages_to_send, write_local_answer
from .reranking import Reranker

MAX_FAILURES_IN_A_ROW = 2  # then stop, so an overloaded service does not use up the request limit
CHARACTERS_PER_TOKEN = 4  # a common rough estimate for English
LIMITATIONS = [
    "The question set is small, so a difference of a few questions can be chance.",
    "The documents and questions are fictional and were written by an AI assistant, not by real users.",
    "Correctness is checked by searching for expected wording, not by human review. A generated answer that uses "
    "other correct words can be counted as wrong, and an answer with an extra mistake can be counted as right.",
    "Statement support compares words and numbers, so it is naturally close to 100% for the local mode, which "
    "quotes. A lower value for generated answers can simply mean that they use other words.",
    "Generated answers can differ between two runs. This is one run.",
]


class Comparison:
    def __init__(self, settings: Settings, embedder: Embedder, reranker: Reranker | None,
                 question_file: Path, documents_folder: Path, only_ids: list[str] | None = None):
        self.questions = [question for question in load_questions((question_file,))
                          if not only_ids or question["id"] in only_ids]
        self.evidence: dict[str, Evidence] = {}
        self.retrieval: dict[str, dict] = {}
        # Search once per question, so that both modes get exactly the same passages.
        with tempfile.TemporaryDirectory(prefix="rag-comparison-") as folder:
            local_settings = replace(settings, data_folder=Path(folder), sample_folder=documents_folder,
                                     answer_writer="local")
            assistant = DocumentAssistant(local_settings, embedder, reranker=reranker)
            assistant.load_sample_documents(WORKSPACE)
            store = assistant.storage.open_workspace(WORKSPACE)
            for question in self.questions:
                evidence = gather_evidence(store, embedder, question["question"], reranker)
                self.evidence[question["id"]] = evidence
                self.retrieval[question["id"]] = measure_retrieval(assistant, question, evidence)
        self.to_send = [question for question in self.questions if self.evidence[question["id"]].may_be_sent]

    def _message(self, question: dict) -> str:
        return build_message(question["question"], passages_to_send(self.evidence[question["id"]]))

    def plan(self) -> dict:
        """Count the requests and their size. Sends nothing."""
        fixed = len(SYSTEM_PROMPT) + len(json.dumps(ANSWER_SCHEMA))
        sizes = [(fixed + len(self._message(question))) // CHARACTERS_PER_TOKEN for question in self.to_send]
        return {"questions": len(self.questions), "requests": len(sizes), "input_tokens": sum(sizes),
                "largest_request": max(sizes, default=0)}

    def _fingerprint(self, question: dict, model: str) -> str:
        """A saved answer is reused only for the same model, instructions, question and passages."""
        return hashlib.sha256(f"{model}\n{SYSTEM_PROMPT}\n{self._message(question)}".encode()).hexdigest()

    def run(self, writer: ApiWriter, progress_file: Path, max_requests: int,
            seconds_between: float) -> tuple[dict | None, str]:
        """Ask the missing questions. Returns the result once every question has an answer."""
        saved = {}
        if progress_file.exists():
            for line in progress_file.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                saved[entry["fingerprint"]] = entry["written"]
        progress_file.parent.mkdir(parents=True, exist_ok=True)

        requests, failures_in_a_row, stopped = 0, 0, ""
        for question in self.to_send:
            fingerprint = self._fingerprint(question, writer.model)
            if fingerprint in saved:
                continue
            if requests == max_requests:
                stopped = "The request limit of this run was reached."
                break
            if requests:
                time.sleep(seconds_between)
            requests += 1
            try:
                written = writer.ask(question["question"], passages_to_send(self.evidence[question["id"]])).model_dump()
            except UnusableAnswerError:
                written = None  # the app would show the local answer here, so that is what is scored
            except ApiUnavailableError as error:
                stopped = str(error)
                failures_in_a_row += 1
                if error.temporary and failures_in_a_row < MAX_FAILURES_IN_A_ROW:
                    continue
                break
            failures_in_a_row = 0
            saved[fingerprint] = written
            with progress_file.open("a", encoding="utf-8") as file:
                file.write(json.dumps({"id": question["id"], "fingerprint": fingerprint, "written": written},
                                      ensure_ascii=False) + "\n")

        answers = {question["id"]: saved[fingerprint] for question in self.to_send
                   if (fingerprint := self._fingerprint(question, writer.model)) in saved}
        if len(answers) < len(self.to_send):
            return None, (f"{stopped} {requests} request(s) sent in this run. {len(answers)} of {len(self.to_send)} answers are saved. "
                          "Run the same command again later to continue.").strip()
        return self._result(writer, answers), f"{requests} request(s) sent in this run."

    def _result(self, writer: ApiWriter, answers: dict[str, dict | None]) -> dict:
        rows: dict[str, list[dict]] = {"local": [], writer.name: []}
        for question in self.questions:
            question_id, evidence = question["id"], self.evidence[question["id"]]
            local = write_local_answer(question["question"], evidence)
            answer = local
            if answers.get(question_id):
                answer = check_written_answer(question["question"], WrittenAnswer(**answers[question_id]),
                                              passages_to_send(evidence), writer.name, writer.label)
            for name, item in (("local", local), (writer.name, answer)):
                rows[name].append({**measure_answer(question, evidence, item), **self.retrieval[question_id]})
        return {
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "writer": writer.name, "model": writer.model,
            "requests": len(self.to_send), "unusable_answers": sum(answer is None for answer in answers.values()),
            "overall": {name: summarize(items) for name, items in rows.items()},
            "by_category": {name: group_summaries(items, "category") for name, items in rows.items()},
            "limitations": LIMITATIONS, "questions": rows,
        }


def format_comparison(result: dict) -> str:
    local, other = "local", result["writer"]
    overall, rows = result["overall"], result["questions"]
    pairs = list(zip(rows[local], rows[other]))
    fixed = [b["id"] for a, b in pairs if b["correct"] and not a["correct"]]
    broken = [b["id"] for a, b in pairs if a["correct"] and not b["correct"]]
    lines = [
        f"# Comparison: local mode and {other} mode", "",
        f"- Questions: {overall[local]['question_count']}, with the same retrieved passages for both modes",
        f"- Model: `{result['model']}`",
        f"- Requests: {result['requests']}. For the other questions our own checks abstained and nothing was sent.",
        f"- Requests without a usable answer, where the app shows the local answer: {result['unusable_answers']}",
        f"- Created: {result['created_at']}", "",
        "## Results", "", f"| Metric | {local} | {other} |", "|---|---|---|",
        *(f"| {name} | {percent(overall[local][key])} | {percent(overall[other][key])} |"
          for key, name in METRIC_NAMES.items()), "",
        f"- Wrong in local mode, right in {other} mode: {len(fixed)} ({', '.join(fixed) or 'none'})",
        f"- Right in local mode, wrong in {other} mode: {len(broken)} ({', '.join(broken) or 'none'})", "",
        "## Correct behaviour by question type", "", f"| Type | Questions | {local} | {other} |", "|---|---|---|---|",
    ]
    for category, summary in result["by_category"][local].items():
        lines.append(f"| {category.replace('_', ' ')} | {summary['question_count']} | {percent(summary['correct_behaviour'])} "
                     f"| {percent(result['by_category'][other][category]['correct_behaviour'])} |")
    lines += ["", f"## Every {other} answer", ""]
    for _, row in pairs:
        outcome = row["answer"] if row["answered"] else f"Abstained: {row['reason']}"
        lines.append(f"- **{row['id']}** ({'correct' if row['correct'] else 'WRONG'}, written by: {row['writer']}): "
                     f"{row['question']}  \n  {' '.join(outcome.split())}")
    return "\n".join(lines + ["", "## Limitations", "", *(f"- {text}" for text in result["limitations"]), ""])


def save_comparison(result: dict, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "comparison_results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    report = folder / "comparison_report.md"
    report.write_text(format_comparison(result), encoding="utf-8")
    return report
