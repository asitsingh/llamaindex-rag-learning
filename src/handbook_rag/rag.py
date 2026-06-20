from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

from llama_index.core import (
    Settings,
    SimpleDirectoryReader,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import NodeWithScore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

from handbook_rag.config import AppConfig


NO_ANSWER = "I don't have enough information in the handbook to answer that."


class Completer(Protocol):
    def complete(self, prompt: str) -> object: ...


@dataclass(frozen=True)
class RetrievedChunk:
    rank: int
    text: str
    source: str
    score: float | None


@dataclass(frozen=True)
class Answer:
    text: str
    chunks: list[RetrievedChunk]


def configure_models(config: AppConfig) -> None:
    """Configure LlamaIndex's global model defaults in one visible place."""
    Settings.embed_model = OpenAIEmbedding(model=config.embed_model)
    Settings.llm = OpenAI(model=config.llm_model, temperature=0)


def ingest(config: AppConfig) -> tuple[int, int]:
    config.validate()
    if not config.data_dir.exists():
        raise FileNotFoundError(f"Document directory does not exist: {config.data_dir}")

    configure_models(config)
    documents = SimpleDirectoryReader(
        input_dir=str(config.data_dir),
        recursive=True,
        required_exts=[".md"],
    ).load_data()
    if not documents:
        raise ValueError(f"No Markdown documents found in {config.data_dir}")

    splitter = SentenceSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )
    nodes = splitter.get_nodes_from_documents(documents)
    index = VectorStoreIndex(nodes)
    config.storage_dir.mkdir(parents=True, exist_ok=True)
    index.storage_context.persist(persist_dir=str(config.storage_dir))
    return len(documents), len(nodes)


def load_index(config: AppConfig) -> VectorStoreIndex:
    if not config.storage_dir.exists():
        raise FileNotFoundError(
            f"Index not found at {config.storage_dir}. Run `handbook-rag ingest` first."
        )
    configure_models(config)
    storage = StorageContext.from_defaults(persist_dir=str(config.storage_dir))
    return load_index_from_storage(storage)


def retrieve(index: VectorStoreIndex, question: str, top_k: int) -> list[RetrievedChunk]:
    question = question.strip()
    if not question:
        raise ValueError("Question must not be empty")
    nodes = index.as_retriever(similarity_top_k=top_k).retrieve(question)
    return chunks_from_nodes(nodes)


def chunks_from_nodes(nodes: Sequence[NodeWithScore]) -> list[RetrievedChunk]:
    chunks: list[RetrievedChunk] = []
    for rank, item in enumerate(nodes, start=1):
        metadata = item.node.metadata or {}
        source = str(metadata.get("file_name") or metadata.get("source") or "unknown")
        chunks.append(
            RetrievedChunk(
                rank=rank,
                text=item.node.get_content().strip(),
                source=Path(source).name,
                score=item.score,
            )
        )
    return chunks


def answer_question(question: str, chunks: Sequence[RetrievedChunk], llm: Completer) -> Answer:
    if not chunks:
        return Answer(text=NO_ANSWER, chunks=[])
    prompt = build_grounded_prompt(question, chunks)
    response = llm.complete(prompt)
    text = getattr(response, "text", str(response)).strip()
    return Answer(text=text or NO_ANSWER, chunks=list(chunks))


def build_grounded_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    context = "\n\n".join(
        f"[{chunk.rank}] Source: {chunk.source}\n{chunk.text}" for chunk in chunks
    )
    return f"""You answer questions using only the handbook excerpts below.

Rules:
- Do not use outside knowledge.
- Cite each factual claim with the relevant excerpt number, for example [1].
- If the excerpts do not contain the answer, respond exactly: {NO_ANSWER}
- Keep the answer concise.

Handbook excerpts:
{context}

Question: {question}
Answer:"""

