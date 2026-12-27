# RAG Document Assistant

A local-first web application that answers questions about business documents. Every statement is linked to the
passage that supports it, and the assistant declines to answer when it finds no sufficient evidence.

**Stack:** Python · FastAPI · SQLite FTS5 · local embedding and reranking models · plain JavaScript · pytest

> **Demo project.** Quillhaven Software and all documents in `sample_data/` are fictional. This is not client work.

## Highlights

- **Cited answers:** each statement shows its file, page or section, and the highlighted source passage.
- **Abstention:** the assistant says when the documents do not contain an answer, and explains why.
- **Hybrid retrieval:** keyword and semantic search are combined, followed by a local cross-encoder reranker.
- **Structure-aware ingestion:** PDF, TXT and Markdown files keep their pages, headings, tables and procedures.
- **Separate workspaces:** each client has its own database and upload folder.
- **Measured quality:** a repeatable evaluation reports results on held-out questions, including the failures.
- **Private by default:** no API key is needed, and no document text leaves the computer.
- **Optional Gemini mode:** generated answers with verified quotes and a safe fallback to the local mode.

## Quick start

Tested with Python 3.14 on Windows 11. Run these commands in PowerShell from the project folder:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m rag_assistant download-model
.\.venv\Scripts\python.exe -m rag_assistant
```

Then open <http://localhost:8000>. The first start indexes the sample documents in the `demo` workspace.

`download-model` fetches two models from Hugging Face once (about 155 MB in total). Without them, the application uses
simpler built-in methods and shows a notice. On macOS or Linux, use `.venv/bin/python` instead.

**Questions to try**

| Question | What it shows |
|---|---|
| What does error QH-507 mean? | Exact code lookup in a table |
| Is single sign-on available on Growth, and what does it cost? | Facts from two documents |
| How do I connect a mailbox? | A complete procedure |
| Is Quillhaven Desk HIPAA compliant? | Abstention |

## How it works

```mermaid
flowchart LR
    subgraph Indexing
        A[Upload] --> B[Extract text and structure] --> C[Split into passages] --> D[(SQLite database<br/>per workspace)]
    end
    subgraph Answering
        Q[Question] --> K[Keyword search]
        Q --> S[Semantic search]
        K --> F[Rank fusion]
        S --> F
        F --> R[Reranking] --> E{Enough evidence?}
        E -- yes --> W[Answer with citations]
        E -- no --> N[Abstain with a reason]
    end
    D --> K
    D --> S
```

### Design decisions

- **Passages never cross a section heading,** so each citation points to one section. Tables and procedures stay whole
  up to 280 words. Longer ones are split between rows or steps.
- **Two search methods complement each other.** Keyword search finds codes such as `QH-507`; semantic search finds
  passages that use different words. Reciprocal rank fusion merges the lists without comparing their scores.
- **The reranker scores single sentences, table rows and steps.** It decides only when it is confident. Otherwise, a
  similarity check decides.
- **The assistant abstains** when a name or code appears in no document, when a key word of the question is not covered,
  or when the evidence is too weak.
- **Workspaces are separate database files,** so a missing filter in a query cannot expose another client's passages.

### Project structure

| Path | Responsibility |
|---|---|
| `rag_assistant/ingestion.py`, `chunking.py` | File validation, text extraction and passages |
| `rag_assistant/embeddings.py`, `storage.py` | Local embeddings, databases and the keyword index |
| `rag_assistant/retrieval.py`, `reranking.py` | Hybrid search, rank fusion and reranking |
| `rag_assistant/evidence.py` | Selection of exact evidence and the abstention decision |
| `rag_assistant/generation.py`, `api_writers.py` | Cited answers, statement checks and the optional API modes |
| `rag_assistant/evaluation.py`, `comparison.py` | Quality metrics, reports and the comparison of modes |
| `rag_assistant/assistant.py`, `web.py`, `static/` | Application logic, JSON API and web interface |
| `evaluation/`, `sample_data/`, `tests/` | Question sets and reports, fictional documents, automated tests |

## Evaluation

The results below cover 50 questions that were written from the documents alone, without access to the code. They were
not used for tuning, and each version was run on them once.

| Metric | Without reranker | With reranker |
|---|---|---|
| **Correct behaviour** (right answer or right abstention) | 60.0% | **66.0%** |
| Fully correct answers | 44.1% | **52.9%** |
| Correct abstention on unanswerable questions | 93.8% | 93.8% |
| Wrong abstention on answerable questions (lower is better) | 38.2% | **35.3%** |
| Expected passage in the top 3 search results | 88.2% | 88.2% |

**Correct behaviour with the reranker, by question type**

| Direct | Exact term | Two documents | Casual wording | Unanswerable |
|---|---|---|---|---|
| 8 of 9 | 5 of 6 | 5 of 7 | **0 of 12** | 15 of 16 |

**What the results mean**

- The reranker fixed 3 of 50 questions and broke none. This is encouraging, but the sample is small.
- Casually worded questions are the main weakness. Search often finds the right passage, but the local mode does not
  recognise it as an answer.
- Correct abstention was lower on the development questions (77.3%), so some related but wrong answers are to be expected.
- All statements carried a citation and matched their source. This is expected, because the local mode quotes the documents.

The [full report](evaluation/results/evaluation_report.md) lists every wrong result. It covers these 50 questions and 74
development questions. To run the evaluation again, which takes about two minutes and replaces the saved report:

```powershell
.\.venv\Scripts\python.exe -m rag_assistant evaluate
```

<details>
<summary><strong>Question sets</strong></summary>

| File in `evaluation/` | Questions | Use |
|---|---|---|
| `questions.json` | 44 | Development |
| `questions_2.json` | 30 | Development; earlier held-out set |
| `questions_3.json` | 50 | Held-out set of the results above; development from now on |
| `holdout_questions.json` | 50 | New held-out set without published results |

</details>

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

110 tests cover ingestion, search, reranking, citations, abstention, deletion, reindexing, workspace isolation, invalid
uploads, the web API, the metrics and the API modes. API tests use fake clients, and real network requests are blocked.

## Optional Gemini mode

In this mode, Google Gemini writes the answer from the passages that the local search has found.

**Status:** working, but its answer quality has not been measured. In small trials with 6 known questions,
`gemini-3.6-flash` answered 5, all correctly, and `gemini-3.8-flash` answered 1, correctly. The other requests failed or
timed out. A larger comparison was stopped when the free quota ran out, and its partial results were not scored.

To enable it, copy `.env.example` to `.env`, set `ANSWER_WRITER=gemini`, `GEMINI_API_KEY` and `GEMINI_MODEL`, and restart
the application.

- **Data sent:** the question, up to 6 retrieved passages with their section headings, and fixed instructions.
- **Verification:** each statement needs an exact quote from a cited passage. Statements with an unknown quote or an
  unsupported number are removed.
- **Fallback:** after a missing key, a used-up quota or an API error, the local result is shown with a notice.

`python -m rag_assistant compare` counts the requests of a comparison between both modes. It sends them only with `--send`.
A similar mode for the paid Anthropic API (`ANSWER_WRITER=claude`) has been tested only with a fake client.

## Privacy and security

- The server listens only on `127.0.0.1` and rejects requests from other websites.
- Documents, indexes and models stay in `data/`. Git ignores this folder and `.env`.
- API keys are read only from `.env` and are never logged or shown in the interface.
- Document content is displayed as plain text, so embedded HTML cannot run.
- Deleting a document removes its file, passages, vectors and keyword entries. Copies in backups are not affected.
- On the free Gemini tier, Google may use submitted data to improve its products, and people may review it. Do not use it
  with confidential or personal documents. Check Google's current terms before any client use.

**Required before production use:** authentication and access control, HTTPS, encrypted storage and backups, audit logs, a
retention policy, malware scanning, rate limits and monitoring.

## Limitations

- The local mode quotes text. It cannot combine facts, calculate or summarise.
- Automatic checks compare quotes, words and numbers. They can miss a statement that reverses the meaning of its source.
- Each question is answered independently, without conversation memory.
- Only English is supported. Scanned PDFs need OCR first, and complex PDF layouts can be read incorrectly.
- Semantic search compares every vector in a workspace, which suits thousands of passages but not very large collections.
- The evaluation uses six short fictional documents and questions written by an AI assistant. Correctness is checked by
  expected wording, not by human review, so results on real documents will differ.

## Using your own documents

1. Create a workspace and upload the documents.
2. Write test questions in the format of `evaluation/questions.json`, including some the documents cannot answer.
3. Measure the quality. The report is saved in the ignored `data/reports/` folder:

   ```powershell
   .\.venv\Scripts\python.exe -m rag_assistant evaluate --questions my_questions.json --documents my_folder
   ```
