"""
test_pipeline.py

Tests for rag.serving.pipeline. Every layer and loader the Pipeline uses is a fake that records how it was built and
called, so no model, index or LLM is loaded.
"""

import json
import os
import types

import pytest
import yaml

from common import constants
from common.args import EmbedderArgs
from common.args import QueryArgs
from common.args import QueryLLMArgs
from common.args import RetrievalArgs
from rag.serving import pipeline as pipeline_module
from rag.serving.context import ContextBuilder
from rag.serving.pipeline import Pipeline
from rag.serving.prompt import PromptBuilder
from schema.retrieved import Retrieved


class PipelineRecord:
    """
    What every fake was given, in order.
    """

    def __init__(self):
        """
        Input: none.
        Output: nothing.
        What it does: starts empty records and the query layer's answer, which a test can change.
        """
        self.loaded_chunks = []
        self.built_embedding_models = []
        self.loaded_bm25 = []
        self.loaded_faiss = []
        self.loaded_vectordbs = []
        self.built_query_layers = []
        self.built_retrieval_layers = []
        self.query_calls = []
        self.retrieve_calls = []
        self.events = []
        # The path of the test pipeline config the pipeline is given
        self.pipeline_config_path = None
        # What the fake query layer gives back: (queries, hashes, paths)
        self.query_result = None
        # What the fake retrieval gives back: query text -> the chunk ids it finds
        self.chunk_ids_by_query_text = {}


def save_config(tmp_path, query_output_path):
    """
    Input: tmp_path; query_output_path, the value of inputs.query_output_path.
    Output: the path of the saved config file.
    What it does: saves a pipeline config with one input.
    """
    config_path = os.path.join(str(tmp_path), "pipeline_config_test.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"inputs": {"query_output_path": query_output_path}}, f)
    return config_path


def save_best_setup(tmp_path, dense_index_type="FAISS", query_type="original"):
    """
    Input: tmp_path; dense_index_type, FAISS, VECTORDB or another text; query_type.
    Output: the path of the saved best setup file.
    What it does: saves a best setup file in the shape the benchmark saves, with test values.
    """
    faiss_args = None
    vectordb_args = None
    if dense_index_type == "FAISS":
        faiss_args = {"faiss_type": "faiss_flatip", "index_path": "out/indexes/faiss_test"}
    if dense_index_type == "VECTORDB":
        vectordb_args = {"collection_name": "qdrant_test", "qdrant_url": "http://qdrant-test:6333"}
    best_setup_dict = {
        "rank": 1,
        "setup": {
            "setup_hash": "testsetuphash",
            "build_hash": "testbuildhash",
            "embedder_args": {
                "embedding_provider": "huggingface", "model_name": "fake-model", "batch_size": 4,
                "normalize_embeddings": True,
            },
            "chunk_hash": "testchunkhash",
            "chunk_path": "out/chunks/chunks_test",
            "bm25_index_path": "out/indexes/bm25_test",
            "dense_index_type": dense_index_type,
            "faiss_args": faiss_args,
            "vectordb_args": vectordb_args,
            "query_args": {
                "query_llm_args": {
                    "llm_model": "ollama_chat/llama3.1:8b", "max_tokens": 100, "timeout_seconds": 30,
                    "ollama_api_base": "http://ollama-test:11434", "ollama_context_length": 32768,
                },
                "query_type": query_type,
                "n_multi_qus": 3,
            },
            "query_output_path": "setup/own/queries",
            "retrieval_args": {
                "reranking": False, "top_k": 3, "rerank_top_k": 2, "cross_encoder_model": "fake-cross-encoder",
            },
            "retrieved_output_path": "out/retrieved",
        },
    }
    best_setup_path = os.path.join(str(tmp_path), "best_setup_test.json")
    with open(best_setup_path, "w", encoding="utf-8") as f:
        json.dump(best_setup_dict, f)
    return best_setup_path


def make_query(query_text, query_type="original"):
    """
    Input: query_text, the transformed query; query_type.
    Output: a placeholder Query holding only the fields the pipeline reads.
    What it does: builds one query for the fake query layer to give back.
    """
    return types.SimpleNamespace(query_type=query_type, transformed_query=query_text, question_id="q1")


def use_fakes(monkeypatch, tmp_path, query_output_path="config/queries"):
    """
    Input: pytest's monkeypatch fixture; tmp_path; query_output_path, the value saved in the config.
    Output: a PipelineRecord the fakes fill.
    What it does: saves a test config file, keeps its path in the record, and replaces every loader and layer the Pipeline uses with
    a fake that records its arguments.
    """
    record = PipelineRecord()
    record.pipeline_config_path = save_config(tmp_path, query_output_path)

    def fake_load_chunks(chunk_path, chunk_hash):
        """
        Input: the arguments of load_chunks.
        Output: a placeholder dict of chunks.
        What it does: records the chunk path and hash.
        """
        record.loaded_chunks.append((chunk_path, chunk_hash))
        return {"chunk1": "chunk"}

    def fake_make_embedding_model(embedder_args):
        """
        Input: the argument of make_embedding_model.
        Output: a placeholder embedding model.
        What it does: records the embedder args.
        """
        record.built_embedding_models.append(embedder_args)
        return "embedding model"

    def fake_load_bm25_index_from_path(bm25_index_path):
        """
        Input: the argument of load_bm25_index_from_path.
        Output: a placeholder BM25 index.
        What it does: records the path.
        """
        record.loaded_bm25.append(bm25_index_path)
        return "bm25 index"

    def fake_load_faiss_index_from_path(faiss_type, faiss_index_path, embedding_model):
        """
        Input: the arguments of load_faiss_index_from_path.
        Output: a placeholder FAISS index.
        What it does: records the FAISS type, the path and the embedding model.
        """
        record.loaded_faiss.append((faiss_type, faiss_index_path, embedding_model))
        return "faiss index"

    def fake_load_vectordb_from_path(collection_name, embedding_model, qdrant_url):
        """
        Input: the arguments of load_vectordb_from_path.
        Output: a placeholder vector DB.
        What it does: records the collection name, the embedding model and the Qdrant url.
        """
        record.loaded_vectordbs.append((collection_name, embedding_model, qdrant_url))
        return "vectordb index"

    class FakeQueryTransformation:
        """
        Stand-in for QueryTransformation: records how it was built and what it was asked.
        """

        def __init__(self, query_args, query_output_path):
            """
            Input: the arguments of QueryTransformation.
            Output: nothing.
            What it does: records the query args and the output folder.
            """
            record.built_query_layers.append((query_args, query_output_path))

        def query(self, question_id, question):
            """
            Input: the arguments of query.
            Output: the query result of the record.
            What it does: records the question id and the question.
            """
            record.events.append("query")
            record.query_calls.append((question_id, question))
            return record.query_result

    class FakeRetrieval:
        """
        Stand-in for Retrieval: records how it was built and every query it was asked to retrieve.
        """

        def __init__(self, retrieval_args, retrieved_output_path):
            """
            Input: the arguments of Retrieval.
            Output: nothing.
            What it does: records the retrieval args and the output folder.
            """
            record.built_retrieval_layers.append((retrieval_args, retrieved_output_path))

        def retrieve(self, query, query_hash, build_hash, chunks, embedding_model, bm25_index, dense_index, dense_index_type):
            """
            Input: the arguments of retrieve.
            Output: a placeholder result.
            What it does: records every argument and gives back a Retrieved holding the chunk ids the test set for the query text.
            """
            record.events.append("retrieve")
            record.retrieve_calls.append(
                (query, query_hash, build_hash, chunks, embedding_model, bm25_index, dense_index, dense_index_type)
            )
            chunks = []
            for chunk_id in record.chunk_ids_by_query_text.get(query.transformed_query, []):
                chunks.append(types.SimpleNamespace(chunk_id=chunk_id, chunk_texts=f"text of {chunk_id}", source="report.pdf", page_numbers=[0]))
            retrieved = Retrieved(question_id=query.question_id, reranking=False, top_k=3, rerank_top_k=2, chunks=chunks)
            return retrieved, "hash", "path"

    monkeypatch.setattr(pipeline_module, "load_chunks", fake_load_chunks)
    monkeypatch.setattr(pipeline_module, "make_embedding_model", fake_make_embedding_model)
    monkeypatch.setattr(pipeline_module, "load_bm25_index_from_path", fake_load_bm25_index_from_path)
    monkeypatch.setattr(pipeline_module, "load_faiss_index_from_path", fake_load_faiss_index_from_path)
    monkeypatch.setattr(pipeline_module, "load_vectordb_from_path", fake_load_vectordb_from_path)
    monkeypatch.setattr(pipeline_module, "QueryTransformation", FakeQueryTransformation)
    monkeypatch.setattr(pipeline_module, "Retrieval", FakeRetrieval)
    return record


# ---------- building the pipeline ----------


def test_pipeline_loads_the_chunks_embedding_model_and_indexes_of_a_faiss_setup(tmp_path, monkeypatch):
    """
    Input: a best setup with a FAISS dense index.
    Output: what the loaders were given.
    What it does: checks the chunks, embedding model, BM25 index and FAISS index are loaded from the setup file's
    values, and the vector DB is not loaded.
    """
    record = use_fakes(monkeypatch, tmp_path)

    Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "FAISS"))

    assert record.loaded_chunks == [("out/chunks/chunks_test", "testchunkhash")]
    assert record.built_embedding_models == [
        EmbedderArgs(embedding_provider="huggingface", model_name="fake-model", batch_size=4, normalize_embeddings=True)
    ]
    assert record.loaded_bm25 == ["out/indexes/bm25_test"]
    assert record.loaded_faiss == [("faiss_flatip", "out/indexes/faiss_test", "embedding model")]
    assert record.loaded_vectordbs == []


def test_pipeline_loads_the_vectordb_of_a_vectordb_setup(tmp_path, monkeypatch):
    """
    Input: a best setup with a vector DB dense index.
    Output: what the loaders were given.
    What it does: checks the Qdrant collection is loaded with its url and FAISS is not loaded.
    """
    record = use_fakes(monkeypatch, tmp_path)

    Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "VECTORDB"))

    assert record.loaded_vectordbs == [("qdrant_test", "embedding model", "http://qdrant-test:6333")]
    assert record.loaded_faiss == []


def test_pipeline_raises_for_an_unknown_dense_index_type(tmp_path, monkeypatch):
    """
    Input: a best setup whose dense index type is neither FAISS nor VECTORDB.
    Output: ValueError.
    What it does: checks the pipeline stops instead of running without a dense index.
    """
    record = use_fakes(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="dense_index_type"):
        Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "OTHER"))


def test_pipeline_raises_when_the_chunks_are_missing(tmp_path, monkeypatch):
    """
    Input: a load_chunks that finds no saved chunks.
    Output: FileNotFoundError.
    What it does: checks the pipeline tells the user to run the build first.
    """
    record = use_fakes(monkeypatch, tmp_path)
    monkeypatch.setattr(pipeline_module, "load_chunks", lambda chunk_path, chunk_hash: None)

    with pytest.raises(FileNotFoundError, match="build.sh"):
        Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "FAISS"))


def test_pipeline_builds_the_query_layer_with_the_config_folder_and_the_retrieval_layer_with_the_setup_folder(tmp_path, monkeypatch):
    """
    Input: a config with query_output_path "config/queries" and a setup with its own query and retrieved folders.
    Output: how the two layers were built.
    What it does: checks the query layer gets the config's query folder, not the setup's, and the retrieval layer gets
    the setup's retrieved folder, with the args rebuilt from the setup file.
    """
    record = use_fakes(monkeypatch, tmp_path, query_output_path="config/queries")

    pipeline = Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "FAISS", query_type="rewritten"))

    query_args, query_output_path = record.built_query_layers[0]
    assert query_output_path == "config/queries"
    assert isinstance(query_args, QueryArgs)
    assert query_args.query_type == "rewritten"
    assert query_args.n_multi_qus == 3
    assert query_args.query_llm_args == QueryLLMArgs(
        llm_model="ollama_chat/llama3.1:8b", max_tokens=100, timeout_seconds=30,
        ollama_api_base="http://ollama-test:11434", ollama_context_length=32768,
    )
    assert record.built_retrieval_layers == [
        (RetrievalArgs(reranking=False, top_k=3, rerank_top_k=2, cross_encoder_model="fake-cross-encoder"), "out/retrieved")
    ]
    assert isinstance(pipeline.context_builder, ContextBuilder)
    assert isinstance(pipeline.prompt_builder, PromptBuilder)
    assert pipeline.answer is None


# ---------- invoke ----------


def test_invoke_makes_the_queries_first_and_then_retrieves_each_query(tmp_path, monkeypatch):
    """
    Input: one question that the query layer turns into one query.
    Output: what the query layer and retrieval were given, and what invoke returned.
    What it does: checks the query layer is called first with the question, retrieval is called once with the query and
    everything the pipeline loaded.
    """
    record = use_fakes(monkeypatch, tmp_path)
    pipeline = Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "FAISS"))
    query = make_query("What is X?")
    record.query_result = ([query], ["queryhash"], ["querypath"])

    pipeline.invoke("q1", "What is X?")

    assert record.events == ["query", "retrieve"]
    assert record.query_calls == [("q1", "What is X?")]
    assert record.retrieve_calls == [
        (query, "queryhash", "testbuildhash", {"chunk1": "chunk"}, "embedding model", "bm25 index", "faiss index", "FAISS")
    ]


def test_invoke_retrieves_each_query_of_a_multi_query_one_at_a_time(tmp_path, monkeypatch):
    """
    Input: one question that the query layer turns into three queries.
    Output: the retrieve calls.
    What it does: checks retrieval is called once per query, in the order of the queries, each with its own hash.
    """
    record = use_fakes(monkeypatch, tmp_path)
    pipeline = Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "FAISS", query_type="multi"))
    queries = [make_query("one", "multi"), make_query("two", "multi"), make_query("three", "multi")]
    record.query_result = (queries, ["hash1", "hash2", "hash3"], ["path1", "path2", "path3"])

    pipeline.invoke("q1", "What is X?")

    assert record.events == ["query", "retrieve", "retrieve", "retrieve"]
    retrieved_queries = []
    retrieved_hashes = []
    for retrieve_call in record.retrieve_calls:
        retrieved_queries.append(retrieve_call[0])
        retrieved_hashes.append(retrieve_call[1])
    assert retrieved_queries == queries
    assert retrieved_hashes == ["hash1", "hash2", "hash3"]


def test_invoke_skips_a_hyde_query_the_llm_refused_to_write(tmp_path, monkeypatch):
    """
    Input: one question whose HyDE query is the "I don't know" text.
    Output: the retrieve calls.
    What it does: checks nothing is retrieved for it and invoke runs without error.
    """
    record = use_fakes(monkeypatch, tmp_path)
    pipeline = Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "FAISS", query_type="hyde"))
    refused_query = make_query(constants.I_DONT_KNOW, "hyde")
    record.query_result = ([refused_query], ["hydehash"], ["hydepath"])

    pipeline.invoke("q1", "What is X?")

    assert record.events == ["query"]
    assert record.retrieve_calls == []


def test_invoke_does_not_skip_an_i_dont_know_query_of_another_type(tmp_path, monkeypatch):
    """
    Input: one query of type original whose text is the "I don't know" text.
    Output: the retrieve calls.
    What it does: checks only HyDE queries are skipped for that text.
    """
    record = use_fakes(monkeypatch, tmp_path)
    pipeline = Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "FAISS"))
    query = make_query(constants.I_DONT_KNOW, "original")
    record.query_result = ([query], ["originalhash"], ["originalpath"])

    pipeline.invoke("q1", constants.I_DONT_KNOW)

    assert len(record.retrieve_calls) == 1
