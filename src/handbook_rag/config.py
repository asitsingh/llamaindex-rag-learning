from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AppConfig:
    data_dir: Path = Path("data/handbook")
    storage_dir: Path = Path("storage")
    llm_model: str = "gpt-4.1-mini"
    embed_model: str = "text-embedding-3-small"
    chunk_size: int = 512
    chunk_overlap: int = 50
    top_k: int = 3

    @classmethod
    def from_env(cls) -> "AppConfig":
        return cls(
            data_dir=Path(os.getenv("RAG_DATA_DIR", "data/handbook")),
            storage_dir=Path(os.getenv("RAG_STORAGE_DIR", "storage")),
            llm_model=os.getenv("RAG_LLM_MODEL", "gpt-4.1-mini"),
            embed_model=os.getenv("RAG_EMBED_MODEL", "text-embedding-3-small"),
            chunk_size=_positive_int("RAG_CHUNK_SIZE", 512),
            chunk_overlap=_nonnegative_int("RAG_CHUNK_OVERLAP", 50),
            top_k=_positive_int("RAG_TOP_K", 3),
        )

    def validate(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE")


def _positive_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _nonnegative_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value

