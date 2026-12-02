"""
test_retrieval.py

Tests for rag.serving.retrieval (retrieval, single_retrieval and cache) and the retrieved paths. The hybrid retriever and
the cross-encoder are replaced with fakes, so no model or index is loaded. Every result is saved in a folder under tmp_path.
"""

import types

import pytest

from langchain_core.documents import Document as LangchainDocument

from common import paths
from common.args import RetrievalArgs
from common.constants import ORIGINAL_QUERY
from rag.serving.retrieval import retrieval as retrieval_module
from rag.serving.retrieval.cache import load_retrieved
from rag.serving.retrieval.cache import save_retrieved
from rag.serving.retrieval.retrieval import Retrieval
from rag.serving.retrieval.single_retrieval import documents_to_chunks
from schema.chunk import Chunk
from schema.query import Query
from schema.retrieved import Retrieved


def make_chunk(chunk_id):
    """
    Input: chunk_id.
    Output: a Chunk with that id and placeholder fields.
    What it does: builds the Chunk the fakes return.
    """
    return Chunk(chunk_id=chunk_id, chunk_texts=f"text {chunk_id}", chunk_size=2, chunk_type="fixed", source="file.pdf", page_numbers=[0])


def make_retrieval_args(**overrides):
    """
    Input: any RetrievalArgs field as a keyword argument.
    Output: a RetrievalArgs with top_k 3, rerank_top_k 2 and no reranking, plus the overrides.
    What it does: fills in defaults for every field not overridden.
    """
    field_values = {"reranking": False, "top_k": 3, "rerank_top_k": 2, "cross_encoder_model": "fake-cross-encoder"}
    for field_name in overrides:
        field_values[field_name] = overrides[field_name]
    return RetrievalArgs(**field_values)


def make_query(query_type=ORIGINAL_QUERY, transformed_query="what is a cat"):
    """
    Input: query_type; transformed_query.
    Output: a Query of question "q1".
    What it does: builds the Query the tests retrieve with.
    """
    return Query(query_type=query_type, llm="", llm_model="", question_id="q1", original_question="what is a cat", transformed_query=transformed_query)


class FakeRetriever:
    """
    Stand-in for the hybrid retriever. It returns the documents of chunk ids c0..c4 for any text and counts its calls.
    """

    call_count = 0

    def invoke(self, text):
        """
        Input: text, ignored.
        Output: five Documents, best first.
        What it does: counts the call and returns the documents.
        """
        FakeRetriever.call_count += 1
        documents = []
        for number in range(5):
            documents.append(LangchainDocument(page_content=f"text c{number}", metadata={"chunk_id": f"c{number}"}))
        return documents


class FakeReranker:
    """
    Stand-in for CrossEncoderReranker. It keeps the last top_n documents, so the order changes.
    """

    def __init__(self, model, top_n):
        """
        Input: model, ignored; top_n, the documents to keep.
        Output: nothing.
        What it does: stores top_n.
        """
        self.top_n = top_n

    def compress_documents(self, documents, question):
        """
        Input: documents; question, ignored.
        Output: the last top_n documents, reversed.
        What it does: stands in for the cross-encoder reranking.
        """
        kept = list(documents)[-self.top_n:]
        kept.reverse()
        return kept


@pytest.fixture
def fake_retrieval(monkeypatch):
    """
    Input: pytest's monkeypatch fixture.
    Output: the FakeRetriever class, with its call count cleared.
    What it does: replaces the hybrid retriever, the cross-encoder and the reranker in the retrieval module.
    """
    FakeRetriever.call_count = 0
    monkeypatch.setattr(retrieval_module, "make_hybrid_retriever", lambda dense_vector_store, bm25_index, top_k: FakeRetriever())
    monkeypatch.setattr(retrieval_module, "HuggingFaceCrossEncoder", lambda model_name: None)
    monkeypatch.setattr(retrieval_module, "CrossEncoderReranker", FakeReranker)
    return FakeRetriever


@pytest.fixture
def indexes():
    """
    Input: none.
    Output: (chunks, embedding_model, bm25_index, dense_index).
    What it does: builds five chunks and fakes whose embedding model name is "model-a" in both the model and the index.
    """
    chunks = {}
    for number in range(5):
        chunks[f"c{number}"] = make_chunk(f"c{number}")
    embedding_model = types.SimpleNamespace(model_name="model-a")
    dense_index = types.SimpleNamespace(vector_store=types.SimpleNamespace(embeddings=types.SimpleNamespace(model_name="model-a")))
    return chunks, embedding_model, None, dense_index


def retrieve_one(retrieval, query, indexes, query_hash="qh"):
    """
    Input: retrieval; query; indexes, the indexes fixture; query_hash.
    Output: what retrieve returns.
    What it does: calls retrieve with build hash "bh".
    """
    chunks, embedding_model, bm25_index, dense_index = indexes
    return retrieval.retrieve(query, query_hash, "bh", chunks, embedding_model, bm25_index, dense_index, "FAISS")


@pytest.mark.parametrize("overrides", [{"top_k": 0}, {"rerank_top_k": 0}, {"top_k": 2, "rerank_top_k": 3}, {"reranking": True, "cross_encoder_model": " "}])
def test_constructor_raises_for_invalid_setting(fake_retrieval, tmp_path, overrides):
    with pytest.raises(ValueError):
        Retrieval(make_retrieval_args(**overrides), str(tmp_path / "retrieved"))


def test_constructor_creates_the_folder(fake_retrieval, tmp_path):
    Retrieval(make_retrieval_args(), str(tmp_path / "retrieved"))
    assert (tmp_path / "retrieved").is_dir()


def test_constructor_builds_the_reranker_only_with_reranking(fake_retrieval, tmp_path):
    assert Retrieval(make_retrieval_args(), str(tmp_path)).reranker is None
    assert Retrieval(make_retrieval_args(reranking=True), str(tmp_path)).reranker is not None


def test_retrieve_without_reranking_keeps_top_k_chunks(fake_retrieval, tmp_path, indexes):
    retrieval = Retrieval(make_retrieval_args(), str(tmp_path))
    retrieved, retrieved_hash, retrieved_path = retrieve_one(retrieval, make_query(), indexes)
    assert [chunk.chunk_id for chunk in retrieved.chunks] == ["c0", "c1", "c2"]
    assert (retrieved.reranking, retrieved.top_k, retrieved.rerank_top_k, retrieved.question_id) == (False, 3, 0, "q1")
    assert retrieved_path == paths.get_retrieved_file_path(str(tmp_path), retrieved_hash)


def test_retrieve_with_reranking_keeps_rerank_top_k_chunks(fake_retrieval, tmp_path, indexes):
    retrieval = Retrieval(make_retrieval_args(reranking=True), str(tmp_path))
    retrieved, _, _ = retrieve_one(retrieval, make_query(), indexes)
    assert [chunk.chunk_id for chunk in retrieved.chunks] == ["c2", "c1"]
    assert (retrieved.reranking, retrieved.rerank_top_k) == (True, 2)


def test_retrieve_loads_the_saved_result_without_searching(fake_retrieval, tmp_path, indexes):
    retrieval = Retrieval(make_retrieval_args(), str(tmp_path))
    first, first_hash, _ = retrieve_one(retrieval, make_query(), indexes)
    calls_after_first = FakeRetriever.call_count
    second, second_hash, _ = retrieve_one(retrieval, make_query(), indexes)
    assert FakeRetriever.call_count == calls_after_first
    assert second == first
    assert second_hash == first_hash


def test_retrieve_raises_when_the_embedding_model_differs_from_the_index(fake_retrieval, tmp_path, indexes):
    chunks, _, bm25_index, dense_index = indexes
    retrieval = Retrieval(make_retrieval_args(), str(tmp_path))
    other_model = types.SimpleNamespace(model_name="model-b")
    with pytest.raises(ValueError):
        retrieval.retrieve(make_query(), "qh", "bh", chunks, other_model, bm25_index, dense_index, "FAISS")


def test_retrieved_hash_changes_with_the_settings_that_shape_the_result():
    base = paths.get_retrieved_hash("bh", make_retrieval_args(), "qh")
    assert paths.get_retrieved_hash("bh", make_retrieval_args(), "qh") == base
    assert paths.get_retrieved_hash("other", make_retrieval_args(), "qh") != base
    assert paths.get_retrieved_hash("bh", make_retrieval_args(), "other") != base
    assert paths.get_retrieved_hash("bh", make_retrieval_args(top_k=4), "qh") != base
    assert paths.get_retrieved_hash("bh", make_retrieval_args(reranking=True), "qh") != base
    assert paths.get_retrieved_hash("bh", make_retrieval_args(rerank_top_k=1), "qh") == base


def test_cache_saves_and_loads_the_whole_retrieved(tmp_path):
    retrieved = Retrieved(question_id="q1", reranking=False, top_k=3, rerank_top_k=0, chunks=[make_chunk("c0"), make_chunk("c1")])
    file_path = str(tmp_path / "folder" / "r.json")
    assert load_retrieved(file_path, retrieved.question_id) is None
    save_retrieved(file_path, retrieved)
    assert load_retrieved(file_path, retrieved.question_id) == retrieved
    with open(file_path, encoding="utf-8") as f:
        assert "question_id" not in f.read()
    assert load_retrieved(file_path, "another id").question_id == "another id"


def test_documents_to_chunks_follows_the_document_order():
    chunks = {"a": make_chunk("a"), "b": make_chunk("b")}
    documents = [LangchainDocument(page_content="", metadata={"chunk_id": "b"}), LangchainDocument(page_content="", metadata={"chunk_id": "a"})]
    assert [chunk.chunk_id for chunk in documents_to_chunks(documents, chunks)] == ["b", "a"]
