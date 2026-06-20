import json
from pathlib import Path

from handbook_rag.evaluation import EvalCase, evaluate_case, load_cases
from handbook_rag.rag import Answer, RetrievedChunk


def test_load_cases(tmp_path: Path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(
        json.dumps(
            [
                {
                    "question": "How much?",
                    "expected_source": "benefits.md",
                    "expected_terms": ["$1,500"],
                }
            ]
        ),
        encoding="utf-8",
    )

    assert load_cases(path) == [
        EvalCase("How much?", "benefits.md", ("$1,500",))
    ]


def test_evaluate_case_scores_retrieval_and_answer_separately() -> None:
    case = EvalCase("How much?", "benefits.md", ("$1,500",))
    chunks = [RetrievedChunk(1, "Budget: $1,500", "benefits.md", 0.9)]

    result = evaluate_case(
        case,
        lambda _: chunks,
        lambda _question, evidence: Answer("The budget is $1,500 [1].", evidence),
    )

    assert result.source_hit is True
    assert result.answer_hit is True


def test_unanswerable_case_only_scores_refusal() -> None:
    case = EvalCase("What is the Wi-Fi password?", None, ("enough information",))
    chunks = [RetrievedChunk(1, "MFA is required.", "security.md", 0.2)]

    result = evaluate_case(
        case,
        lambda _: chunks,
        lambda _question, evidence: Answer(
            "I don't have enough information in the handbook to answer that.", evidence
        ),
    )

    assert result.source_hit is True
    assert result.answer_hit is True
