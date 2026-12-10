"""
test_setup_loader.py

Tests for mcp_server.setup_loader. Every loader is replaced with a fake, so no model or index is used.
"""

import json

import pytest

from mcp_server import setup_loader


def write_setup(tmp_path, dense_index_type):
    """
    Input: tmp_path; dense_index_type.
    Output: the path of a setup file.
    What it does: writes a best setup file with the multi query type.
    """
    setup = {
        "build_hash": "build1",
        "embedder_args": {"embedding_provider": "huggingface", "model_name": "fake-model", "batch_size": 4, "normalize_embeddings": True},
        "chunk_hash": "chunkhash",
        "chunk_path": "out/chunks",
        "bm25_index_path": "out/bm25",
        "dense_index_type": dense_index_type,
        "faiss_args": {"faiss_type": "faiss_hnsw", "index_path": "out/faiss", "nprobe": 8},
        "vectordb_args": {"collection_name": "collection", "qdrant_url": "http://qdrant-test:6333"},
        "query_args": {
            "query_llm_args": {"llm_model": "ollama_chat/model", "max_tokens": 10, "timeout_seconds": 10, "ollama_api_base": None, "ollama_context_length": None},
            "query_type": "multi",
            "n_multi_qus": 3,
        },
        "retrieval_args": {"reranking": True, "top_k": 20, "rerank_top_k": 5, "cross_encoder_model": "fake-cross-encoder"},
        "retrieved_output_path": "out/retrieved",
    }
    setup_path = tmp_path / "setup.json"
    setup_path.write_text(json.dumps({"dataset_name": "dataset", "setup": setup}), encoding="utf-8")
    return str(setup_path)


def use_fake_loaders(monkeypatch):
    """
    Input: monkeypatch.
    Output: nothing.
    What it does: replaces every loader with one that returns a name for what it loaded.
    """
    monkeypatch.setattr(setup_loader, "load_chunks", lambda path, chunk_hash: {"d1_0": "chunk"})
    monkeypatch.setattr(setup_loader, "make_embedding_model", lambda embedder_args: "embedding model")
    monkeypatch.setattr(setup_loader, "load_bm25_index_from_path", lambda path: "bm25 index")
    monkeypatch.setattr(setup_loader, "load_faiss_index_from_path", lambda faiss_type, path, model, nprobe: "faiss index")
    monkeypatch.setattr(setup_loader, "load_vectordb_from_path", lambda name, model, url: "vector db")


def test_load_setup_sets_the_query_type_to_original(tmp_path, monkeypatch):
    use_fake_loaders(monkeypatch)
    loaded_setup = setup_loader.load_setup(write_setup(tmp_path, "FAISS"))
    assert loaded_setup.query_args.query_type == "original"
    assert loaded_setup.retrieval_args.reranking is True
    assert loaded_setup.dense_index == "faiss index"
    assert loaded_setup.vectordb_args is None


def test_load_setup_loads_the_vector_db_of_a_vectordb_setup(tmp_path, monkeypatch):
    use_fake_loaders(monkeypatch)
    loaded_setup = setup_loader.load_setup(write_setup(tmp_path, "VECTORDB"))
    assert loaded_setup.dense_index == "vector db"
    assert loaded_setup.faiss_args is None


def test_load_setup_refuses_an_unknown_dense_index_type(tmp_path, monkeypatch):
    use_fake_loaders(monkeypatch)
    with pytest.raises(ValueError, match="dense_index_type"):
        setup_loader.load_setup(write_setup(tmp_path, "OTHER"))
