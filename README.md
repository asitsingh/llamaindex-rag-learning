# Ask the Handbook: Learn RAG with LlamaIndex

This small CLI makes every stage of retrieval-augmented generation visible. It indexes a
fictional employee handbook, retrieves semantically relevant chunks, generates grounded answers
with citations, and measures retrieval and answer quality against a controlled test set.

## What you will learn

1. **Ingestion:** source documents become LlamaIndex `Document` objects with metadata.
2. **Chunking:** documents become smaller `Node` objects suitable for retrieval.
3. **Embedding:** OpenAI converts each node into a vector representing its meaning.
4. **Indexing:** vectors and their source nodes are persisted locally.
5. **Retrieval:** a question vector is compared with stored vectors to rank likely evidence.
6. **Generation:** only retrieved evidence is placed in the model prompt.
7. **Grounding and citations:** the prompt requires claims to refer to numbered evidence.
8. **Evaluation:** retrieval quality is measured separately from answer quality.

## Setup

You need Python 3.11+, `uv`, and an OpenAI API key. API usage incurs provider charges.

```bash
uv sync --extra dev
cp .env.example .env
# Edit .env and set OPENAI_API_KEY.
```

The model names, chunk settings, top-k value, document directory, and storage directory are all
configurable in `.env`. The defaults are examples, not claims about the newest available models.

## Learning workflow

### 1. Build the index

```bash
uv run handbook-rag ingest
```

Read `data/handbook/` first. Then change `RAG_CHUNK_SIZE`, delete `storage/`, and ingest again to
observe how source documents become a different number of chunks.

### 2. Inspect retrieval without an LLM answer

```bash
uv run handbook-rag retrieve "How much can I spend on a course?"
```

The CLI prints rank, source filename, similarity score, and text. Try changing `RAG_TOP_K` and
asking a vague question to see how retrieval precision changes.

### 3. Generate a grounded answer

```bash
uv run handbook-rag ask "How much can I spend on a course without manager approval?"
```

The numbered citations in the answer correspond to the numbered evidence printed below it.
Compare the answer with `src/handbook_rag/rag.py::build_grounded_prompt`.

### 4. Evaluate the pipeline

```bash
uv run handbook-rag eval
```

Retrieval hit rate asks whether the expected source appeared in the top-k evidence. Answer term
rate checks whether known facts appeared in the generated response. These simple metrics are
intentionally inspectable; they are a starting point, not a complete production RAG evaluation.

### 5. Test locally without API calls

```bash
uv run pytest
uv run ruff check .
```

## Suggested experiments

- Compare chunk sizes of 128, 256, and 512 tokens.
- Compare `RAG_TOP_K=1` with `RAG_TOP_K=5`.
- Add a conflicting policy version and include effective-date metadata.
- Ask an unsupported question, such as the office Wi-Fi password, and inspect whether retrieval
  still supplies irrelevant context.
- Add a reranker after recording a baseline retrieval hit rate.

## Deliberate limitations

The project uses a local LlamaIndex vector store, Markdown only, synchronous API calls, and simple
term-based evaluation. Authentication, a web UI, hybrid search, reranking, and production
observability are excluded so the core RAG mechanics remain clear.

