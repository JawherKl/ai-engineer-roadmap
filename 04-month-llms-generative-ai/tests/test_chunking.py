import pytest
from chunking import chunk_text, chunk_documents


def test_chunking_is_bounded_and_nonempty():
    text = "\n\n".join(["Paragraph one " + "alpha " * 50, "Paragraph two " + "beta " * 50])
    chunks = chunk_text(text, chunk_size=120, overlap=20)
    assert chunks
    assert all(0 < len(chunk) <= 120 for chunk in chunks)


def test_chunk_documents_preserves_source_metadata():
    docs = [{"id": "handbook.md", "text": "hello world " * 20, "metadata": {"version": 3}}]
    chunks = chunk_documents(docs, chunk_size=60, overlap=10)
    assert chunks
    assert all(c["metadata"]["source_id"] == "handbook.md" for c in chunks)
    assert all("chunk-" in c["id"] for c in chunks)


def test_invalid_chunk_settings_raise():
    with pytest.raises(ValueError):
        chunk_text("x", 10, 10)
