"""
test_retrieval_service.py

Tests for mcp_server.retrieval_service with a fake retrieval layer.
"""

from common.args import EmbedderArgs
from common.args import FaissArgs
from common.args import QueryArgs
from common.args import QueryLLMArgs
from common.args import RetrievalArgs
from mcp_server import retrieval_service
from mcp_server.setup_loader import LoadedSetup
from schema.chunk import Chunk
from schema.retrieved import Retrieved


class FakeRetrieval:
    def __init__(self, retrieval_args, retrieved_output_path):
        """
        Input: the arguments of Retrieval.
        Output: nothing.
        What it does: stands in for Retrieval and keeps the last query it was given.
        """
        self.query = None
        self.error = None

    def retrieve(self, query, query_hash, build_hash, chunks, embedding_model, bm25_index, dense_index, dense_index_type, use_cache):
        """
        Input: the arguments of Retrieval.retrieve.
        Output: (Retrieved, hash, path) with one fixed chunk.
        What it does: raises its error if it has one.
        """
        self.query = query
        if self.error is not None:
            raise self.error
        chunk = Chunk(chunk_id="d1_3", chunk_texts="some text", chunk_size=2, chunk_type="fixed", source="file.pdf", page_numbers=[0, 1])
        retrieved = Retrieved(question_id=query.question_id, reranking=True, top_k=20, rerank_top_k=5, chunks=[chunk])
        return retrieved, "hash", "path"


def make_service(monkeypatch):
    """
    Input: monkeypatch.
    Output: a RetrievalService over the fake retrieval.
    What it does: builds a LoadedSetup with placeholder indexes.
    """
    monkeypatch.setattr(retrieval_service, "Retrieval", FakeRetrieval)
    query_llm_args = QueryLLMArgs(llm_model="ollama_chat/model", max_tokens=10, timeout_seconds=10, ollama_api_base=None, ollama_context_length=None)
    loaded_setup = LoadedSetup(
        dataset_name="dataset",
        build_hash="build1",
        embedder_args=EmbedderArgs(embedding_provider="huggingface", model_name="fake-model", batch_size=4, normalize_embeddings=True),
        faiss_args=FaissArgs(faiss_type="faiss_hnsw", index_path="out/faiss", nprobe=8),
        vectordb_args=None,
        query_args=QueryArgs(query_llm_args=query_llm_args, query_type="original", n_multi_qus=3),
        retrieval_args=RetrievalArgs(reranking=True, top_k=20, rerank_top_k=5, cross_encoder_model="fake-cross-encoder"),
        retrieved_output_path="out/retrieved",
        chunks={},
        embedding_model=None,
        bm25_index=None,
        dense_index_type="FAISS",
        dense_index=None,
    )
    return retrieval_service.RetrievalService(loaded_setup, use_cache=False, max_question_length=20)


def test_retrieve_searches_the_question_as_written(monkeypatch):
    service = make_service(monkeypatch)
    response = service.retrieve("q1", "What is X?")
    assert service.retrieval.query.query_type == "original"
    assert service.retrieval.query.transformed_query == "What is X?"
    assert service.retrieval.query.question_id == "q1"
    assert response.status.state == "successful"
    assert response.question_id == "q1"
    assert response.chunks[0].rank == 1
    assert response.chunks[0].document_id == "d1"
    assert response.chunks[0].page_numbers == [1, 2]
    assert response.setup.faiss_type == "faiss_hnsw"
    assert response.setup.collection_name is None


def test_retrieve_fails_on_an_empty_question(monkeypatch):
    response = make_service(monkeypatch).retrieve("q1", "  ")
    assert response.status.state == "failed"
    assert response.question_id == "q1"
    assert response.chunks == []


def test_retrieve_fails_on_a_question_that_is_too_long(monkeypatch):
    service = make_service(monkeypatch)
    response = service.retrieve("q1", "x" * 21)
    assert response.status.state == "failed"
    assert response.question_id == "q1"
    assert service.retrieval.query is None


def test_retrieve_reports_an_error_of_the_retrieval_layer(monkeypatch):
    service = make_service(monkeypatch)
    service.retrieval.error = RuntimeError("index broke")
    response = service.retrieve("q1", "What is X?")
    assert response.status.state == "failed"
    assert response.question_id == "q1"
    assert response.status.dev_msg == "RuntimeError: index broke"
