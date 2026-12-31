import numpy as np
import pytest
from vector_store import NumpyVectorStore
from embeddings import HashingEmbedder


def test_vector_store_cosine_order_and_metadata_filter():
    store = NumpyVectorStore()
    vectors = np.array([[1, 0], [0, 1], [0.8, 0.2]], dtype=np.float32)
    store.add(["a", "b", "c"], vectors, ["A", "B", "C"], [{"team":"x"}, {"team":"y"}, {"team":"x"}])
    rows = store.search(np.array([1, 0]), top_k=2)
    assert [r["id"] for r in rows] == ["a", "c"]
    filtered = store.search(np.array([1, 0]), top_k=5, where={"team":"y"})
    assert [r["id"] for r in filtered] == ["b"]


def test_store_save_load(tmp_path):
    store = NumpyVectorStore()
    store.add(["x"], np.array([[1.0, 2.0]]), ["example"], [{"source_id":"x.md"}])
    store.save(tmp_path / "idx")
    loaded = NumpyVectorStore.load(tmp_path / "idx")
    assert loaded.records[0]["metadata"]["source_id"] == "x.md"
    assert loaded.search(np.array([1.0, 2.0]))[0]["id"] == "x"


def test_hash_embedder_is_deterministic():
    embedder = HashingEmbedder(64)
    a = embedder.encode(["reliable support service"])
    b = embedder.encode(["reliable support service"])
    assert np.allclose(a, b)
    assert a.shape == (1, 64)
