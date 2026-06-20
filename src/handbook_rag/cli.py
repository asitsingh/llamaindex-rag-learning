from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from handbook_rag.config import AppConfig
from handbook_rag.evaluation import evaluate_case, load_cases
from handbook_rag.rag import Answer, answer_question, ingest, load_index, retrieve


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Learn RAG with a transparent handbook CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("ingest", help="Chunk, embed, and persist the handbook")

    retrieve_parser = subparsers.add_parser("retrieve", help="Show retrieved evidence only")
    retrieve_parser.add_argument("question")

    ask_parser = subparsers.add_parser("ask", help="Answer using retrieved evidence")
    ask_parser.add_argument("question")

    eval_parser = subparsers.add_parser("eval", help="Run the small RAG evaluation set")
    eval_parser.add_argument("--cases", type=Path, default=Path("evals/questions.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = make_parser().parse_args(argv)
    config = AppConfig.from_env()
    try:
        config.validate()
        _require_api_key()
        if args.command == "ingest":
            documents, chunks = ingest(config)
            print(f"Indexed {documents} documents as {chunks} chunks in {config.storage_dir}")
            return 0

        index = load_index(config)
        if args.command == "retrieve":
            chunks = retrieve(index, args.question, config.top_k)
            _print_chunks(chunks)
            return 0

        if args.command == "ask":
            chunks = retrieve(index, args.question, config.top_k)
            _print_answer(answer_question(args.question, chunks, _llm()))
            return 0

        return _run_eval(args.cases, index, config)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def _run_eval(path: Path, index: object, config: AppConfig) -> int:
    cases = load_cases(path)
    llm = _llm()
    results = [
        evaluate_case(
            case,
            lambda question: retrieve(index, question, config.top_k),  # type: ignore[arg-type]
            lambda question, chunks: answer_question(question, chunks, llm),
        )
        for case in cases
    ]
    for result in results:
        retrieval = "PASS" if result.source_hit else "FAIL"
        answer = "PASS" if result.answer_hit else "FAIL"
        print(f"[{retrieval}/{answer}] {result.question}")
        if not result.source_hit:
            print(f"  expected {result.expected_source}; got {', '.join(result.retrieved_sources)}")
    source_rate = sum(result.source_hit for result in results) / len(results)
    answer_rate = sum(result.answer_hit for result in results) / len(results)
    print(f"\nRetrieval hit rate: {source_rate:.0%}")
    print(f"Answer term rate:   {answer_rate:.0%}")
    return 0 if source_rate == 1.0 and answer_rate == 1.0 else 1


def _llm() -> object:
    from llama_index.core import Settings

    return Settings.llm


def _require_api_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing. Copy .env.example to .env and set it.")


def _print_chunks(chunks: list[object]) -> None:
    if not chunks:
        print("No chunks retrieved.")
        return
    for chunk in chunks:
        score = "n/a" if chunk.score is None else f"{chunk.score:.4f}"  # type: ignore[attr-defined]
        print(f"\n[{chunk.rank}] {chunk.source} | similarity={score}")  # type: ignore[attr-defined]
        print(chunk.text)  # type: ignore[attr-defined]


def _print_answer(answer: Answer) -> None:
    print("\nAnswer\n------")
    print(answer.text)
    print("\nRetrieved evidence\n------------------")
    _print_chunks(list(answer.chunks))


if __name__ == "__main__":
    raise SystemExit(main())
