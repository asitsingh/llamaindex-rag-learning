import pytest

from handbook_rag.config import AppConfig


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValueError, match="smaller"):
        AppConfig(chunk_size=100, chunk_overlap=100).validate()


def test_valid_config() -> None:
    AppConfig(chunk_size=100, chunk_overlap=20).validate()

