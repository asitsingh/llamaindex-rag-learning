from types import SimpleNamespace

from llama_index.core.schema import TextNode
from llama_index.core.schema import NodeWithScore

from handbook_rag.rag import (
    NO_ANSWER,
    RetrievedChunk,
    answer_question,
    build_grounded_prompt,
    chunks_from_nodes,
)


class FakeLLM:
    def __init__(self, text: str) -> None:
        self.text = text
        self.last_prompt = ""

    def complete(self, prompt: str) -> object:
        self.last_prompt = prompt
        return SimpleNamespace(text=self.text)


def test_metadata_becomes_source_citation() -> None:
    node = TextNode(text="Employees receive 20 days.", metadata={"file_name": "leave.md"})
    chunks = chunks_from_nodes([NodeWithScore(node=node, score=0.91)])

    assert chunks[0].source == "leave.md"
    assert chunks[0].score == 0.91
    assert chunks[0].rank == 1


def test_prompt_contains_numbered_context_and_grounding_rules() -> None:
    chunks = [RetrievedChunk(1, "The allowance is $75.", "expenses.md", 0.8)]
    prompt = build_grounded_prompt("What is the allowance?", chunks)

    assert "[1] Source: expenses.md" in prompt
    assert "The allowance is $75." in prompt
    assert "Do not use outside knowledge" in prompt
    assert NO_ANSWER in prompt


def test_answer_uses_llm_and_keeps_evidence() -> None:
    llm = FakeLLM("It is $75 [1].")
    chunks = [RetrievedChunk(1, "The allowance is $75.", "expenses.md", 0.8)]

    answer = answer_question("What is the allowance?", chunks, llm)

    assert answer.text == "It is $75 [1]."
    assert answer.chunks == chunks
    assert "What is the allowance?" in llm.last_prompt


def test_no_chunks_refuses_without_calling_llm() -> None:
    llm = FakeLLM("should not be used")
    answer = answer_question("Unknown?", [], llm)

    assert answer.text == NO_ANSWER
    assert llm.last_prompt == ""

