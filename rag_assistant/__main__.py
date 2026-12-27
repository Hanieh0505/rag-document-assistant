"""Command line.

    python -m rag_assistant                  start the web app
    python -m rag_assistant evaluate         run the evaluation and write the report
    python -m rag_assistant compare          plan a comparison with Gemini (sends nothing without --send)
    python -m rag_assistant download-model   download the two local models once (about 155 MB)
"""
import argparse
from dataclasses import replace
from pathlib import Path

from .config import load_settings


def start_web_app(settings, port: int):
    import uvicorn

    from .assistant import DocumentAssistant
    from .web import create_app

    assistant = DocumentAssistant(settings)
    if assistant.notice:
        print(f"Note: {assistant.notice}")
    print(f"Open http://localhost:{port} in your browser. Press Ctrl+C to stop.")
    uvicorn.run(create_app(assistant), host="127.0.0.1", port=port, log_level="warning")


def load_models(settings):
    from .embeddings import create_embedder
    from .reranking import create_reranker

    embedder, notice = create_embedder(settings)
    reranker, reranker_notice = create_reranker(settings)
    for text in filter(None, [notice, reranker_notice]):
        print(f"Note: {text}")
    return embedder, reranker


def evaluate(settings, questions: Path | None, documents: Path | None):
    from .evaluation import METRIC_NAMES, percent, run_evaluation, save_results

    if (questions is None) != (documents is None):
        raise SystemExit("Use --questions and --documents together.")
    embedder, reranker = load_models(settings)
    result = run_evaluation(settings, embedder, reranker=reranker,
                            question_files=(questions,) if questions else None, documents_folder=documents)
    # Results about your own documents may be private, so they go to the ignored data folder.
    report = save_results(result, settings.data_folder / "reports" if questions else settings.evaluation_results_folder)
    splits = result["by_split"]
    print(f"{'':62}" + "".join(f"{name:>8}" for name in ["all", *splits]))
    for key, name in METRIC_NAMES.items():
        values = [result["overall"][key]] + [summary[key] for summary in splits.values()]
        print(f"{name:62}" + "".join(f"{percent(value):>8}" for value in values))
    print(f"\nReport: {report}")


def compare(settings, arguments):
    from .api_writers import create_api_writer
    from .comparison import Comparison, save_comparison
    from .evaluation import METRIC_NAMES, percent

    holdout = settings.evaluation_files[-1]
    questions = arguments.questions or holdout
    embedder, reranker = load_models(settings)
    comparison = Comparison(settings, embedder, reranker, questions, settings.sample_folder, arguments.ids)
    plan = comparison.plan()
    print(f"{plan['questions']} questions, at most {plan['requests']} requests, about {plan['input_tokens']:,} input "
          f"tokens in total and {plan['largest_request']:,} in the largest request.")
    if not arguments.send:
        print("Nothing was sent. Add --send to make these requests.")
        return
    writer, notice = create_api_writer(replace(settings, answer_writer="gemini"))
    if writer is None:
        raise SystemExit(notice)
    reports = settings.data_folder / "reports"
    result, message = comparison.run(writer, reports / "comparison_progress.jsonl",
                                     arguments.max_requests, arguments.seconds_between)
    print(message)
    if result is None:
        return
    is_full_holdout = questions == holdout and not arguments.ids
    report = save_comparison(result, settings.evaluation_results_folder if is_full_holdout else reports)
    print(f"{'':62}{'local':>8}{writer.name:>8}")
    for key, name in METRIC_NAMES.items():
        print(f"{name:62}" + "".join(f"{percent(result['overall'][mode][key]):>8}" for mode in ("local", writer.name)))
    print(f"\nReport: {report}")


def main():
    parser = argparse.ArgumentParser(prog="python -m rag_assistant")
    commands = parser.add_subparsers(dest="command")
    serve = commands.add_parser("serve", help="start the web app (default)")
    serve.add_argument("--port", type=int, default=8000)
    evaluation = commands.add_parser("evaluate", help="run the evaluation and write the report")
    evaluation.add_argument("--questions", type=Path, help="your own questions file")
    evaluation.add_argument("--documents", type=Path, help="folder with the documents for your questions")
    comparison = commands.add_parser("compare", help="compare the local mode with Gemini; only counts requests without --send")
    comparison.add_argument("--send", action="store_true", help="really send the requests to Gemini")
    comparison.add_argument("--questions", type=Path, help="questions file about the sample documents (default: held-out set)")
    comparison.add_argument("--ids", nargs="+", help="only these question ids")
    comparison.add_argument("--max-requests", type=int, default=60)
    comparison.add_argument("--seconds-between", type=float, default=13.0, help="pause between requests")
    commands.add_parser("download-model", help="download the local search and reranker models once")
    arguments = parser.parse_args()
    settings = load_settings()

    if arguments.command == "evaluate":
        evaluate(settings, arguments.questions, arguments.documents)
    elif arguments.command == "compare":
        compare(settings, arguments)
    elif arguments.command == "download-model":
        from .embeddings import LocalModelEmbedder
        from .reranking import LocalReranker
        LocalModelEmbedder(settings, allow_download=True)
        LocalReranker(settings, allow_download=True)
        print(f"The models are ready in {settings.model_folder}")
    else:
        start_web_app(settings, getattr(arguments, "port", 8000))


if __name__ == "__main__":
    main()
