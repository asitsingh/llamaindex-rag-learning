from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from handbook_rag.rag import Answer, RetrievedChunk


@dataclass(frozen=True)
class EvalCase:
    question: str
    expected_source: str | None
    expected_terms: tuple[str, ...]


@dataclass(frozen=True)
class EvalResult:
    question: str
    source_hit: bool
    answer_hit: bool
    expected_source: str | None
    retrieved_sources: tuple[str, ...]


def load_cases(path: Path) -> list[EvalCase]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalCase(
            question=item["question"],
            expected_source=item.get("expected_source"),
            expected_terms=tuple(item.get("expected_terms", [])),
        )
        for item in raw
    ]


def evaluate_case(
    case: EvalCase,
    retrieve_fn: Callable[[str], list[RetrievedChunk]],
    answer_fn: Callable[[str, list[RetrievedChunk]], Answer],
) -> EvalResult:
    chunks = retrieve_fn(case.question)
    answer = answer_fn(case.question, chunks)
    sources = tuple(chunk.source for chunk in chunks)
    normalized_answer = answer.text.casefold()
    return EvalResult(
        question=case.question,
        source_hit=case.expected_source is None or case.expected_source in sources,
        answer_hit=all(term.casefold() in normalized_answer for term in case.expected_terms),
        expected_source=case.expected_source,
        retrieved_sources=sources,
    )
