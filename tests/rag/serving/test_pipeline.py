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
from common.error_messages import ANSWER_EVAL_FAILED_DEV_MESSAGE
from common.error_messages import PIPELINE_SUCCESS_DEV_MESSAGE
from common.error_messages import PipelineError
from common.args import EmbedderArgs
from common.args import OllamaArgs
from common.args import QueryArgs
from common.args import QueryLLMArgs
from common.args import RetrievalArgs
from rag.serving import pipeline as pipeline_module
from rag.serving.context import ContextBuilder
from rag.serving.pipeline import Pipeline
from rag.serving.pipeline import PipelineStartupError
from rag.serving.prompt import PromptBuilder
from schema.answer import Answer
from schema.answer_eval import AnswerEval
from schema.citation import Citation
from schema.llm import LLMArgs
from schema.llm import LLMCost
from schema.response import Model
from schema.response import Status
from schema.retrieved import Retrieved


class FakeCountingLLMProvider:
    """
    Stand-in for an LLMProvider's running totals: a test or fake adds a call, compute_cost reads the totals.
    """

    def __init__(self, llm_model):
        """
        Input: llm_model.
        Output: nothing.
        What it does: starts the totals at 0.
        """
        self.llm_model = llm_model
        self.input_tokens = 0
        self.output_tokens = 0
        self.total_cost = 0.0
        self.number_of_calls = 0

    def add_call(self, input_tokens, output_tokens, cost):
        """
        Input: the tokens and cost of one call.
        Output: nothing.
        What it does: adds them to the totals.
        """
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.total_cost += cost
        self.number_of_calls += 1

    def compute_cost(self):
        """
        Input: none.
        Output: an LLMCost of the totals.
        What it does: nothing else.
        """
        return LLMCost(
            llm_model=self.llm_model, number_of_calls=self.number_of_calls, input_tokens=self.input_tokens, cache_creation_tokens=0,
            cache_read_tokens=0, output_tokens=self.output_tokens, total_cost=self.total_cost,
        )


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
        self.built_answer_layers = []
        self.answer_calls = []
        self.query_calls = []
        self.retrieve_calls = []
        self.events = []
        # The path of the test pipeline config the pipeline is given
        self.pipeline_config_path = None
        # What the fake query layer gives back: (queries, hashes, paths)
        self.query_result = None
        # What the fake retrieval gives back: query text -> the chunk ids it finds
        self.chunk_ids_by_query_text = {}
        # What the fake answer layer gives back as the answer text
        self.answer_text = "an answer"
        self.built_judges = []
        self.judge_calls = []


def save_config(tmp_path, query_output_path):
    """
    Input: tmp_path; query_output_path, the value of inputs.query_output_path.
    Output: the path of the saved config file.
    What it does: saves a pipeline config with the query and answer folders, an answer LLM block and an Ollama block.
    """
    config_path = os.path.join(str(tmp_path), "pipeline_config_test.yaml")
    pipeline_config = {
        "inputs": {
            "query_output_path": query_output_path, "answer_output_path": "config/answers",
            "answer_eval_output_path": "config/answer_evals",
        },
        "answer_eval_llm": {"model": "ollama_chat/judge", "max_tokens": 300, "timeout_seconds": 90},
        "answer_llm": {"model": "ollama_chat/llama3.1:8b", "max_tokens": 200, "timeout_seconds": 60},
        "ollama": {"api_base": "http://ollama-answer-test:11434", "context_length": 8192},
    }
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(pipeline_config, f)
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
        "dataset_name": "testdataset",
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
            self.query_llm_provider = None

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

    class FakeAnswerGenerator:
        """
        Stand-in for AnswerGenerator: records how it was built and every prompt it was asked to answer.
        """

        def __init__(self, llm_args, ollama_args, answer_output_path):
            """
            Input: the arguments of AnswerGenerator.
            Output: nothing.
            What it does: records the answer LLM args, the Ollama args and the cache folder.
            """
            record.built_answer_layers.append((llm_args, ollama_args, answer_output_path))
            self.answer_llm_provider = FakeCountingLLMProvider("ollama_chat/llama3.1:8b")
            # Totals of earlier questions, which must not be counted again
            self.answer_llm_provider.add_call(100, 50, 1.0)

        def answer(self, prompt):
            """
            Input: the argument of answer.
            Output: a placeholder Answer holding the answer text of the record.
            What it does: records the prompt.
            """
            record.events.append("answer")
            record.answer_calls.append(prompt)
            self.answer_llm_provider.add_call(11, 7, 0.25)
            return Answer(question_id="q1", answer_texts=record.answer_text)

    class FakeAnswerEvaluation:
        """
        Stand-in for AnswerEvaluation: records how it was built and every live answer it judged.
        """

        def __init__(self, llm_args, ollama_args, answer_eval_output_path):
            """
            Input: the arguments of AnswerEvaluation.
            Output: nothing.
            What it does: records them.
            """
            record.built_judges.append((llm_args, ollama_args, answer_eval_output_path))
            self.answer_eval_llm_provider = FakeCountingLLMProvider("ollama_chat/judge")

        def evaluate_live(self, question_id, question, answer_text, retrieved_context_texts):
            """
            Input: the arguments of evaluate_live.
            Output: a fixed AnswerEval.
            What it does: records the arguments and adds one call to the judge totals.
            """
            record.judge_calls.append((question_id, question, answer_text, retrieved_context_texts))
            self.answer_eval_llm_provider.add_call(20, 3, 0.5)
            return AnswerEval(question_id=question_id, scores={"faithfulness": 1.0, "relevance": 0.5})

    monkeypatch.setattr(pipeline_module, "AnswerEvaluation", FakeAnswerEvaluation)
    monkeypatch.setattr(pipeline_module, "load_chunks", fake_load_chunks)
    monkeypatch.setattr(pipeline_module, "make_embedding_model", fake_make_embedding_model)
    monkeypatch.setattr(pipeline_module, "load_bm25_index_from_path", fake_load_bm25_index_from_path)
    monkeypatch.setattr(pipeline_module, "load_faiss_index_from_path", fake_load_faiss_index_from_path)
    monkeypatch.setattr(pipeline_module, "load_vectordb_from_path", fake_load_vectordb_from_path)
    monkeypatch.setattr(pipeline_module, "QueryTransformation", FakeQueryTransformation)
    monkeypatch.setattr(pipeline_module, "Retrieval", FakeRetrieval)
    monkeypatch.setattr(pipeline_module, "AnswerGenerator", FakeAnswerGenerator)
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


def test_pipeline_raises_a_startup_error_for_an_unknown_dense_index_type(tmp_path, monkeypatch):
    """
    Input: a best setup whose dense index type is neither FAISS nor VECTORDB.
    Output: PipelineStartupError.
    What it does: checks the pipeline stops instead of running without a dense index, naming the dense index type, with
    the ValueError as the cause.
    """
    record = use_fakes(monkeypatch, tmp_path)

    with pytest.raises(PipelineStartupError, match="dense_index_type") as raised:
        Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "OTHER"))

    assert raised.value.pipeline_error == PipelineError.STARTUP_DENSE_INDEX_TYPE
    assert isinstance(raised.value.__cause__, ValueError)


def test_pipeline_raises_a_startup_error_when_the_chunks_are_missing(tmp_path, monkeypatch):
    """
    Input: a load_chunks that finds no saved chunks.
    Output: PipelineStartupError.
    What it does: checks the error is named by the chunks, keeps the client message and tells the developer to run the
    build first.
    """
    record = use_fakes(monkeypatch, tmp_path)
    monkeypatch.setattr(pipeline_module, "load_chunks", lambda chunk_path, chunk_hash: None)

    with pytest.raises(PipelineStartupError, match="build.sh") as raised:
        Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "FAISS"))

    assert raised.value.pipeline_error == PipelineError.STARTUP_CHUNKS
    assert raised.value.message == PipelineError.STARTUP_CHUNKS.message
    assert raised.value.dev_msg.startswith(PipelineError.STARTUP_CHUNKS.dev_msg + " FileNotFoundError : ")
    assert isinstance(raised.value.__cause__, FileNotFoundError)


@pytest.mark.parametrize("failing_name, pipeline_error", [
    ("load_chunks", PipelineError.STARTUP_CHUNKS),
    ("make_embedding_model", PipelineError.STARTUP_EMBEDDING_MODEL),
    ("load_bm25_index_from_path", PipelineError.STARTUP_BM25_INDEX),
    ("load_faiss_index_from_path", PipelineError.STARTUP_DENSE_INDEX),
    ("QueryTransformation", PipelineError.STARTUP_QUERY_RETRIEVAL),
    ("Retrieval", PipelineError.STARTUP_QUERY_RETRIEVAL),
    ("ContextBuilder", PipelineError.STARTUP_UNEXPECTED),
    ("AnswerGenerator", PipelineError.STARTUP_LLM),
    ("AnswerEvaluation", PipelineError.STARTUP_LLM),
])
def test_pipeline_names_a_startup_error_by_the_part_that_failed(tmp_path, monkeypatch, failing_name, pipeline_error):
    """
    Input: one loader or layer that raises while the pipeline is built.
    Output: PipelineStartupError.
    What it does: checks the error carries the startup member of that part.
    """
    record = use_fakes(monkeypatch, tmp_path)

    def build_that_fails(*arguments):
        raise RuntimeError("broken")

    monkeypatch.setattr(pipeline_module, failing_name, build_that_fails)

    with pytest.raises(PipelineStartupError) as raised:
        Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "FAISS"))

    assert raised.value.pipeline_error == pipeline_error


@pytest.mark.parametrize("missing_file, pipeline_error", [
    ("config", PipelineError.STARTUP_CONFIG),
    ("best_setup", PipelineError.STARTUP_BEST_SETUP),
])
def test_pipeline_names_a_startup_error_of_a_missing_file(tmp_path, monkeypatch, missing_file, pipeline_error):
    """
    Input: a pipeline config path or a best setup path with no file.
    Output: PipelineStartupError.
    What it does: checks the error is named by the missing file.
    """
    record = use_fakes(monkeypatch, tmp_path)
    config_path = record.pipeline_config_path
    best_setup_path = save_best_setup(tmp_path, "FAISS")
    missing_path = os.path.join(str(tmp_path), "missing")
    if missing_file == "config":
        config_path = missing_path
    else:
        best_setup_path = missing_path

    with pytest.raises(PipelineStartupError) as raised:
        Pipeline(config_path, best_setup_path)

    assert raised.value.pipeline_error == pipeline_error


def test_pipeline_builds_the_query_layer_with_the_config_folder_and_the_retrieval_layer_with_the_setup_folder(tmp_path, monkeypatch):
    """
    Input: a config with query_output_path "config/queries" and a setup with its own query and retrieved folders.
    Output: how the layers were built.
    What it does: checks the query layer gets the config's query folder, not the setup's, the retrieval layer gets
    the setup's retrieved folder, with the args rebuilt from the setup file, and the answer layer gets the answer LLM
    args, the Ollama args and the cache folder of the config.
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
    assert record.built_answer_layers == [
        (
            LLMArgs(llm_model="ollama_chat/llama3.1:8b", max_tokens=200, timeout_seconds=60),
            OllamaArgs(ollama_api_base="http://ollama-answer-test:11434", ollama_context_length=8192),
            "config/answers",
        )
    ]


# ---------- invoke ----------


def test_invoke_makes_the_queries_first_and_then_retrieves_each_query(tmp_path, monkeypatch):
    """
    Input: one question that the query layer turns into one query.
    Output: what the query layer and retrieval were given, and what invoke returned.
    What it does: checks the query layer is called first with the question, retrieval is called once with the query and
    everything the pipeline loaded, then the answer layer is called once with a prompt that holds the question, and
    the answer text and the texts of the retrieved chunks are returned.
    """
    record = use_fakes(monkeypatch, tmp_path)
    pipeline = Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "FAISS"))
    query = make_query("What is X?")
    record.query_result = ([query], ["queryhash"], ["querypath"])

    record.chunk_ids_by_query_text["What is X?"] = ["c1", "c2"]

    returned = pipeline.invoke("q1", "What is X?")

    assert returned.question == "What is X?"
    assert returned.answer == Answer(question_id="q1", answer_texts="an answer")
    assert returned.citations == []
    assert returned.retrieved_context_texts == ["text of c1", "text of c2"]
    assert record.events == ["query", "retrieve", "answer"]
    assert record.answer_calls[0].user_prompt.endswith("Question: What is X?")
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
    record.chunk_ids_by_query_text["one"] = ["c1"]

    pipeline.invoke("q1", "What is X?")

    assert record.events == ["query", "retrieve", "retrieve", "retrieve", "answer"]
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


def check_failed_response(response, pipeline_error):
    """
    Input: response, a Response; pipeline_error, the member it should have failed with.
    Output: nothing.
    What it does: checks the default answer, the empty lists, the failed state and the client message.
    """
    assert response.answer.answer_texts == "I do not know"
    assert response.answer_eval.scores == {}
    assert response.answer_eval_latency == 0.0
    assert response.citations == []
    assert response.retrieved_context_texts == []
    assert response.status.state == "failed"
    assert response.status.message == pipeline_error.message
    assert response.status.dev_msg.startswith(pipeline_error.dev_msg)


@pytest.mark.parametrize("layer_name, method_name, pipeline_error, reached_steps", [
    ("query_transformation", "query", PipelineError.QUERY_FAILED, 1),
    ("retrieval", "retrieve", PipelineError.RETRIEVAL_FAILED, 2),
    ("context_builder", "context", PipelineError.CONTEXT_FAILED, 3),
    ("prompt_builder", "prompt", PipelineError.PROMPT_FAILED, 4),
    ("answer_generator", "answer", PipelineError.ANSWER_FAILED, 5),
])
def test_invoke_returns_a_failed_response_and_does_not_raise_when_a_step_fails(
    tmp_path, monkeypatch, capsys, layer_name, method_name, pipeline_error, reached_steps
):
    """
    Input: one step that raises.
    Output: what invoke returned and printed.
    What it does: checks invoke never raises, the response is named by the failed step with the error's type and text in
    the dev message, the reached steps are timed, the failed one included, and the others stay 0.0.
    """
    pipeline = make_cited_pipeline(monkeypatch, tmp_path, "an answer")

    def step_that_fails(*arguments):
        raise RuntimeError("broken")

    monkeypatch.setattr(getattr(pipeline, layer_name), method_name, step_that_fails)

    response = pipeline.invoke("q1", "What is X?")

    check_failed_response(response, pipeline_error)
    assert response.status.dev_msg == pipeline_error.dev_msg + " RuntimeError : broken"
    assert "Pipeline error : RuntimeError : broken" in capsys.readouterr().out
    step_seconds = [
        response.latency.query_seconds,
        response.latency.retrieval_seconds,
        response.latency.context_seconds,
        response.latency.prompt_seconds,
        response.latency.answer_seconds,
    ]
    for step_index in range(len(step_seconds)):
        if step_index < reached_steps:
            assert step_seconds[step_index] > 0.0
        else:
            assert step_seconds[step_index] == 0.0
    assert response.latency.total_seconds >= sum(step_seconds)
    assert response.answer_model == Model(llm_model="", input_tokens=0, output_tokens=0, cost_usd=0.0, cache_hit=False)


@pytest.mark.parametrize("question_id, question", [("q1", "  "), ("", "What is X?")])
def test_invoke_fails_for_an_empty_question_or_id_without_running_a_step(tmp_path, monkeypatch, question_id, question):
    """
    Input: an empty question or an empty id.
    Output: the Response.
    What it does: checks the response is named empty question and no layer is called.
    """
    record = use_fakes(monkeypatch, tmp_path)
    pipeline = Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "FAISS"))

    response = pipeline.invoke(question_id, question)

    check_failed_response(response, PipelineError.QUERY_EMPTY)
    assert record.events == []
    assert response.latency.query_seconds == 0.0


@pytest.mark.parametrize("queries", [[], [make_query("What is X?")]])
def test_invoke_fails_when_nothing_is_retrieved(tmp_path, monkeypatch, queries):
    """
    Input: no queries, or one query that finds zero chunks.
    Output: the Response.
    What it does: checks the response is named nothing retrieved and no answer is generated.
    """
    record = use_fakes(monkeypatch, tmp_path)
    pipeline = Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "FAISS"))
    record.query_result = (queries, ["queryhash"], ["querypath"])

    response = pipeline.invoke("q1", "What is X?")

    check_failed_response(response, PipelineError.NOTHING_RETRIEVED)
    assert response.status.dev_msg == PipelineError.NOTHING_RETRIEVED.dev_msg
    assert "answer" not in record.events
    assert response.latency.context_seconds == 0.0


@pytest.mark.parametrize("answer_text", ["It is X. [1]", "I do not know"])
def test_invoke_returns_a_successful_response_with_the_model_and_latency(tmp_path, monkeypatch, answer_text):
    """
    Input: a question that gets an answer, also the answer "I do not know".
    Output: the Response.
    What it does: checks the successful state with no client message, the answer LLM with its tokens and the times.
    """
    pipeline = make_cited_pipeline(monkeypatch, tmp_path, answer_text)

    response = pipeline.invoke("q1", "What is X?")

    assert response.status == Status(state="successful", message="", dev_msg=PIPELINE_SUCCESS_DEV_MESSAGE)
    assert response.answer_model == Model(llm_model="ollama_chat/llama3.1:8b", input_tokens=11, output_tokens=7, cost_usd=0.25, cache_hit=False)
    assert response.query_model == Model(llm_model="", input_tokens=0, output_tokens=0, cost_usd=0.0, cache_hit=False)
    assert response.cost_usd == 0.25
    assert response.answer_eval.scores == {}
    assert response.answer_eval_latency == 0.0
    assert pipeline.dataset_name == "testdataset"
    assert response.latency.answer_seconds > 0.0
    assert response.latency.total_seconds >= response.latency.answer_seconds


def make_cited_pipeline(monkeypatch, tmp_path, answer_text):
    """
    Input: pytest's monkeypatch fixture; tmp_path; answer_text, what the fake answer layer writes.
    Output: a Pipeline whose one query finds the chunks c1, c2 and c3.
    What it does: gives the pipeline chunks with a source and pages, so the citations can be looked up. After the real
    context layer reorders the three chunks, block [1] is c1, block [2] is c3 and block [3] is c2.
    """
    record = use_fakes(monkeypatch, tmp_path)
    pipeline = Pipeline(record.pipeline_config_path, save_best_setup(tmp_path, "FAISS"))
    pipeline.chunks = {
        "c1": types.SimpleNamespace(source="/data/pdfs/report.pdf", page_numbers=[0]),
        "c2": types.SimpleNamespace(source="/data/pdfs/other.pdf", page_numbers=[4, 5]),
        "c3": types.SimpleNamespace(source="/data/pdfs/report.pdf", page_numbers=[2, 3]),
    }
    record.query_result = ([make_query("What is X?")], ["queryhash"], ["querypath"])
    record.chunk_ids_by_query_text["What is X?"] = ["c1", "c2", "c3"]
    record.answer_text = answer_text
    return pipeline


def test_invoke_makes_a_citation_from_one_marker(tmp_path, monkeypatch):
    """
    Input: an answer with the marker [2].
    Output: the Response.
    What it does: checks the citation is the chunk of block 2, with the file name without its folder and the pages plus 1.
    """
    pipeline = make_cited_pipeline(monkeypatch, tmp_path, "It is at the rectory. [2]")

    response = pipeline.invoke("q1", "What is X?")

    assert response.answer.answer_texts == "It is at the rectory. [2]"
    assert response.citations == [Citation(number=2, chunk_id="c3", source="report.pdf", page_numbers=[3, 4])]


def test_invoke_makes_a_citation_for_each_marker_of_two_markers_together(tmp_path, monkeypatch):
    """
    Input: an answer with the markers [2][3] together.
    Output: the citations.
    What it does: checks both markers give a citation, in the order they appear.
    """
    pipeline = make_cited_pipeline(monkeypatch, tmp_path, "Mass is at 8:00. [2][3]")

    response = pipeline.invoke("q1", "What is X?")

    assert response.citations == [
        Citation(number=2, chunk_id="c3", source="report.pdf", page_numbers=[3, 4]),
        Citation(number=3, chunk_id="c2", source="other.pdf", page_numbers=[5, 6]),
    ]


def test_invoke_keeps_a_repeated_marker_once_in_the_order_it_first_appears(tmp_path, monkeypatch):
    """
    Input: an answer with the markers [3], [1] and then [3] again.
    Output: the citations.
    What it does: checks each number appears once, in the order of its first appearance.
    """
    pipeline = make_cited_pipeline(monkeypatch, tmp_path, "One. [3] Two. [1] Three. [3]")

    response = pipeline.invoke("q1", "What is X?")

    assert [citation.number for citation in response.citations] == [3, 1]


@pytest.mark.parametrize("answer_text", ["Cited a block that is not there. [9]", "Cited block zero. [0]"])
def test_invoke_leaves_out_a_marker_with_no_block(tmp_path, monkeypatch, answer_text):
    """
    Input: an answer whose marker points at no block of the three.
    Output: the Response.
    What it does: checks the answer text is kept as written and no citation is made.
    """
    pipeline = make_cited_pipeline(monkeypatch, tmp_path, answer_text)

    response = pipeline.invoke("q1", "What is X?")

    assert response.answer.answer_texts == answer_text
    assert response.citations == []


def test_invoke_makes_no_citation_for_an_answer_with_no_marker(tmp_path, monkeypatch):
    """
    Input: an answer with no marker.
    Output: the Response.
    What it does: checks the citations are empty.
    """
    pipeline = make_cited_pipeline(monkeypatch, tmp_path, "I do not know")

    response = pipeline.invoke("q1", "What is X?")

    assert response.citations == []


def test_invoke_judges_the_answer_only_when_asked_and_outside_the_total_latency(tmp_path, monkeypatch):
    """
    Input: a question with the answer eval on.
    Output: the Response.
    What it does: checks the scores, the judge's tokens and cost, and that the eval is timed on its own.
    """
    pipeline = make_cited_pipeline(monkeypatch, tmp_path, "It is X. [1]")

    response = pipeline.invoke("q1", "What is X?", run_answer_eval=True)

    assert response.status.state == "successful"
    assert response.answer_eval.scores == {"faithfulness": 1.0, "relevance": 0.5}
    assert response.answer_eval_model == Model(llm_model="ollama_chat/judge", input_tokens=20, output_tokens=3, cost_usd=0.5, cache_hit=False)
    assert response.cost_usd == 0.25
    assert response.answer_eval_latency > 0.0


def test_invoke_stays_successful_when_the_answer_eval_fails(tmp_path, monkeypatch):
    """
    Input: a judge that raises.
    Output: the Response.
    What it does: checks the answer stays successful, the scores are empty and the dev message holds the error.
    """
    pipeline = make_cited_pipeline(monkeypatch, tmp_path, "It is X. [1]")

    def judge_that_fails(*arguments):
        raise RuntimeError("judge is down")

    monkeypatch.setattr(pipeline.answer_evaluation, "evaluate_live", judge_that_fails)

    response = pipeline.invoke("q1", "What is X?", run_answer_eval=True)

    assert response.status.state == "successful"
    assert response.status.dev_msg == f"{PIPELINE_SUCCESS_DEV_MESSAGE} {ANSWER_EVAL_FAILED_DEV_MESSAGE} RuntimeError : judge is down"
    assert response.answer.answer_texts == "It is X. [1]"
    assert response.answer_eval.scores == {}


def test_invoke_counts_the_query_llm_tokens_and_cost_of_the_question_only(tmp_path, monkeypatch):
    """
    Input: a query layer with a query LLM that already has earlier totals.
    Output: the Response.
    What it does: checks query_model holds only this question's tokens and cost.
    """
    pipeline = make_cited_pipeline(monkeypatch, tmp_path, "an answer")
    query_llm_provider = FakeCountingLLMProvider("ollama_chat/query")
    query_llm_provider.add_call(500, 400, 2.0)
    pipeline.query_transformation.query_llm_provider = query_llm_provider
    query_result = pipeline.query_transformation.query("q1", "What is X?")

    def query_with_a_call(question_id, question):
        query_llm_provider.add_call(30, 9, 0.125)
        return query_result

    monkeypatch.setattr(pipeline.query_transformation, "query", query_with_a_call)

    response = pipeline.invoke("q1", "What is X?")

    assert response.query_model == Model(llm_model="ollama_chat/query", input_tokens=30, output_tokens=9, cost_usd=0.125, cache_hit=False)
    assert response.cost_usd == 0.375


def test_invoke_keeps_the_cost_spent_before_a_failure(tmp_path, monkeypatch):
    """
    Input: a query LLM that makes a call, and a retrieval that raises.
    Output: the Response.
    What it does: checks the total cost of the failed question holds the query LLM's cost.
    """
    pipeline = make_cited_pipeline(monkeypatch, tmp_path, "an answer")
    query_llm_provider = FakeCountingLLMProvider("ollama_chat/query")
    pipeline.query_transformation.query_llm_provider = query_llm_provider
    query_result = pipeline.query_transformation.query("q1", "What is X?")

    def query_with_a_call(question_id, question):
        query_llm_provider.add_call(30, 9, 0.125)
        return query_result

    def retrieve_that_fails(*arguments):
        raise RuntimeError("broken")

    monkeypatch.setattr(pipeline.query_transformation, "query", query_with_a_call)
    monkeypatch.setattr(pipeline.retrieval, "retrieve", retrieve_that_fails)

    response = pipeline.invoke("q1", "What is X?")

    assert response.status.state == "failed"
    assert response.cost_usd == 0.125


def test_invoke_marks_a_cache_hit_when_an_llm_makes_no_real_call(tmp_path, monkeypatch):
    """
    Input: a first question whose query, answer and judge LLMs make calls, then a repeat where none does.
    Output: the two Responses.
    What it does: checks cache_hit is false for the new question and true for the repeated one, for all three LLMs.
    """
    pipeline = make_cited_pipeline(monkeypatch, tmp_path, "an answer")
    query_llm_provider = FakeCountingLLMProvider("ollama_chat/query")
    pipeline.query_transformation.query_llm_provider = query_llm_provider
    query_result = pipeline.query_transformation.query("q1", "What is X?")

    def query_with_a_call(question_id, question):
        query_llm_provider.add_call(30, 9, 0.125)
        return query_result

    monkeypatch.setattr(pipeline.query_transformation, "query", query_with_a_call)

    first_response = pipeline.invoke("q1", "What is X?", run_answer_eval=True)

    assert first_response.query_model.cache_hit is False
    assert first_response.answer_model.cache_hit is False
    assert first_response.answer_eval_model.cache_hit is False

    monkeypatch.setattr(pipeline.query_transformation, "query", lambda question_id, question: query_result)
    monkeypatch.setattr(pipeline.answer_generator, "answer", lambda prompt: Answer(question_id="q2", answer_texts="an answer"))
    monkeypatch.setattr(
        pipeline.answer_evaluation, "evaluate_live", lambda *arguments: AnswerEval(question_id="q2", scores={})
    )

    second_response = pipeline.invoke("q2", "What is X?", run_answer_eval=True)

    assert second_response.query_model.cache_hit is True
    assert second_response.answer_model.cache_hit is True
    assert second_response.answer_eval_model.cache_hit is True
    assert second_response.cost_usd == 0.0
