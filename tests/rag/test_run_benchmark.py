"""
test_run_benchmark.py

Tests for run_benchmark and the benchmark setup settings. No model, LLM, cross-encoder or Qdrant server is used: every
loader and step the benchmark calls is replaced with a fake that records what it was given.
"""

import argparse
import dataclasses
import json
import os
import sys
import types

import pytest
import yaml

import run_benchmark as run_benchmark_module
from common import constants
from common import paths
from common.args import Bm25IndexingArgs
from common.args import ChunkingArgs
from common.args import EmbedderArgs
from common.args import EmbeddingArgs
from common.args import FaissArgs
from common.args import IngestionArgs
from common.args import QdrantArgs
from common.args import QueryBenchmarkArgs
from common.args import make_setup_benchmark_args
from common.args import parse_benchmark_config
from schema.eval_dataset_metadata import EvalDatasetMetadata
from schema.manifest import Bm25Entry
from schema.manifest import BuildManifest
from schema.manifest import ChunkEntry
from schema.manifest import EmbeddingEntry
from schema.manifest import FaissEntry
from schema.manifest import IngestionEntry
from schema.manifest import VectorDbEntry
from schema.retrieved_eval import ChunkEval
from schema.retrieved_eval import LevelEval
from schema.retrieved_eval import RetrievedEval


QDRANT_URL = "http://qdrant-test:6333"


def make_parsed_args(tmp_path, manifest_path, eval_dataset_metadata_path, query_types=None, reranking=None, n_top_setups=2):
    """
    Input: tmp_path; manifest_path; eval_dataset_metadata_path; query_types, default original only; reranking, the
    reranking strings, default "false" only; n_top_setups.
    Output: an argparse.Namespace standing in for the parsed benchmark config.
    What it does: holds every benchmark setting, with the output folder in tmp_path.
    """
    if query_types is None:
        query_types = [constants.ORIGINAL_QUERY]
    if reranking is None:
        reranking = ["false"]
    return argparse.Namespace(
        manifest_path=manifest_path,
        eval_dataset_metadata_path=eval_dataset_metadata_path,
        output_path=str(tmp_path),
        n_multi_qus=3,
        query_types=query_types,
        query_split="false",
        val_queries_percentage=50,
        test_queries_percentage=50,
        query_llm_model="ollama_chat/llama3.1:8b",
        query_llm_max_tokens=100,
        query_llm_timeout_seconds=30,
        query_llm_ollama_api_base="http://ollama-test:11434",
        query_llm_ollama_context_length=32768,
        reranking=reranking,
        top_k=3,
        nprobe=8,
        rerank_top_k=2,
        cross_encoder_model="fake-cross-encoder",
        n_top_setups=n_top_setups,
    )


def make_manifest(build_hash, dataset_name, with_faiss, with_vectordb):
    """
    Input: build_hash; dataset_name; with_faiss, True to give it a FAISS index; with_vectordb, True to give it a vector DB.
    Output: a BuildManifest of one build setup.
    What it does: builds the manifest with test values. The chunk, BM25, FAISS and vector DB paths hold the build hash,
    so each build's paths are told apart.
    """
    ingestion_entry = IngestionEntry(
        args=IngestionArgs(dataset_size=2, dataset_name=dataset_name, input_path="in", output_path="out", document_type="pdf"),
        hash="ingestionhash",
        path="out/documents",
    )
    chunking_args = ChunkingArgs(chunk_type="fixed", min_chunk_size=2, max_chunk_size=6, fixed_chunk_overlap=2)
    chunk_entry = ChunkEntry(args=chunking_args, hash=f"chunkhash_{build_hash}", path=f"out/chunks/{build_hash}")
    embedder_args = EmbedderArgs(
        embedding_provider="huggingface", model_name="fake-model", batch_size=4, normalize_embeddings=True,
    )
    embedding_entry = EmbeddingEntry(
        args=EmbeddingArgs(embedder_args=embedder_args, chunking_args=chunking_args),
        hash="embeddinghash",
        path=f"out/embeddings/{build_hash}",
    )
    bm25_entry = Bm25Entry(
        args=Bm25IndexingArgs(bm25_k1=1.5, bm25_b=0.75, bm25_tokenizer="whitespace"),
        hash="bm25hash",
        path=f"out/indexes/bm25_{build_hash}",
    )
    faiss_entry = None
    if with_faiss:
        faiss_entry = FaissEntry(
            faiss_type="faiss_flatip", faiss_args=None, hash="faisshash", path=f"out/indexes/faiss_{build_hash}",
        )
    vectordb_entry = None
    if with_vectordb:
        vectordb_entry = VectorDbEntry(
            vectordb_type="qdrant",
            args=QdrantArgs(qdrant_url=QDRANT_URL, qdrant_batch_size=3),
            hash="vectordbhash",
            path=f"qdrant_{build_hash}",
        )
    return BuildManifest(
        dataset_name=dataset_name,
        dataset_size=2,
        build_hash=build_hash,
        ingestion_entry=ingestion_entry,
        chunk_entry=chunk_entry,
        embedder=embedder_args,
        embedding_entry=embedding_entry,
        bm25_index_entry=bm25_entry,
        faiss_index_entry=faiss_entry,
        vectordb_index_entry=vectordb_entry,
    )


def save_manifest_file(tmp_path, manifests):
    """
    Input: tmp_path; manifests, the BuildManifest list.
    Output: the path of the saved manifest JSON.
    What it does: saves the manifests as JSON, which run_benchmark reads for the dataset name of the first entry.
    """
    manifest_dicts = []
    for manifest in manifests:
        manifest_dicts.append(dataclasses.asdict(manifest))
    manifest_path = os.path.join(str(tmp_path), "manifest_test.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_dicts, f)
    return manifest_path


def save_eval_dataset_metadata(tmp_path, dataset_name):
    """
    Input: tmp_path; dataset_name.
    Output: the path of the saved eval dataset metadata JSON.
    What it does: saves metadata with test values and the given dataset name.
    """
    eval_dataset_metadata = EvalDatasetMetadata(
        eval_dataset_hash="testevalhash",
        eval_dataset_path="out/eval_dataset/eval_dataset_testevalhash.json",
        knowledge_graph_path="out/eval_dataset/kg_testevalhash.json",
        content_hash="hash",
        n_evals_generated=2,
        created_at="2026-11-20T00:00:00+00:00",
        dataset_name=dataset_name,
        dataset_size=2,
        documents_path="out/documents/doc_ids_test.json",
        documents_hash="hash",
        eval_dataset_llm_model="anthropic/claude-sonnet-5-5",
        eval_dataset_llm_max_tokens=100,
        eval_dataset_kg_llm_model="anthropic/claude-haiku-5-5",
        eval_dataset_kg_llm_max_tokens=100,
        ollama_context_length=None,
        embedding_model="fake-model",
        n_sample_documents=1,
        n_evals_requested=2,
        sample_documents_seed=42,
        min_document_tokens=500,
        passage_match_chars=80,
        ragas_version="test",
    )
    metadata_path = os.path.join(str(tmp_path), "eval_dataset_testevalhash_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(dataclasses.asdict(eval_dataset_metadata), f)
    return metadata_path


def make_eval_samples(count):
    """
    Input: count, the number of eval samples.
    Output: a list of placeholder eval samples with the ids eval_0, eval_1 and so on.
    What it does: builds samples holding only the id and the question, which is all run_benchmark reads.
    """
    eval_samples = []
    for index in range(count):
        eval_samples.append(types.SimpleNamespace(id=f"eval_{index}", qus=f"Question {index}?", ans="a", context=["c"], doc_ids=["d1"]))
    return eval_samples


class BenchmarkRecord:
    """
    What every fake was given during one run_benchmark call, and the switches that change what the fakes give back.
    """

    def __init__(self, manifests, eval_samples):
        """
        Input: manifests, what load_build_manifests gives back; eval_samples, what load_eval_dataset gives back.
        Output: nothing.
        What it does: starts empty records and the switches off.
        """
        self.manifests = manifests
        self.eval_samples = eval_samples
        # The switches
        self.chunks_missing = False
        self.hyde_refused = False
        # What the fakes were given
        self.loaded_eval_datasets = []
        self.query_args_list = []
        self.query_output_paths = []
        self.query_batch_calls = []
        self.loaded_chunks = []
        self.loaded_faiss = []
        self.loaded_vectordbs = []
        self.retrieve_calls = []
        self.ranked_calls = []
        self.setups = []


def use_fake_benchmark_steps(monkeypatch, manifests, eval_samples):
    """
    Input: pytest's monkeypatch fixture; manifests, what load_build_manifests gives back; eval_samples, what
    load_eval_dataset gives back.
    Output: a BenchmarkRecord the fakes fill.
    What it does: replaces every loader and step run_benchmark calls with a fake that records its arguments.
    """
    record = BenchmarkRecord(manifests, eval_samples)

    def fake_load_eval_dataset(eval_dataset_path):
        """
        Input: the argument of load_eval_dataset.
        Output: the eval samples of the record, or None when the record has none.
        What it does: records the eval dataset path.
        """
        record.loaded_eval_datasets.append(eval_dataset_path)
        return record.eval_samples

    class FakeQueryTransformation:
        """
        Stand-in for QueryTransformation: records its args and output folder, and gives one query per question.
        """

        def __init__(self, query_args, query_output_path, query_benchmark_args):
            """
            Input: the arguments of QueryTransformation.
            Output: nothing.
            What it does: records the query args and the output folder.
            """
            self.query_args = query_args
            record.query_args_list.append(query_args)
            record.query_output_paths.append(query_output_path)

        def query_batch(self, eval_sample_ids, eval_questions):
            """
            Input: the arguments of query_batch, the eval sample ids and their questions.
            Output: for each id, ([one query], [its hash], [its path]). The query text is the question, or the "I don't
            know" text for a HyDE query when the record says the LLM refused.
            What it does: records the ids and questions.
            """
            record.query_batch_calls.append((self.query_args.query_type, list(eval_sample_ids), list(eval_questions)))
            results = {}
            for index in range(len(eval_sample_ids)):
                eval_sample_id = eval_sample_ids[index]
                transformed_query = eval_questions[index]
                if record.hyde_refused and self.query_args.query_type == constants.HYDE_QUERY:
                    transformed_query = constants.I_DONT_KNOW
                query = types.SimpleNamespace(original_question=eval_questions[index], transformed_query=transformed_query, query_type=self.query_args.query_type)
                query_hash = f"{self.query_args.query_type}_{eval_sample_id}"
                results[eval_sample_id] = ([query], [query_hash], [f"queries/{query_hash}.json"])
            return results

    def fake_load_build_manifests(manifest_path):
        """
        Input: the argument of load_build_manifests.
        Output: the manifests of the record.
        What it does: nothing else.
        """
        return record.manifests

    def fake_load_chunks(chunk_path, chunk_hash):
        """
        Input: the arguments of load_chunks.
        Output: one placeholder chunk, or None when the record says the chunks are missing.
        What it does: records the chunk path and hash.
        """
        record.loaded_chunks.append((chunk_path, chunk_hash))
        if record.chunks_missing:
            return None
        return ["chunk"]

    def fake_make_embedding_model(embedder_args):
        """
        Input: the argument of make_embedding_model.
        Output: a placeholder embedding model.
        What it does: nothing else.
        """
        return "embedding model"

    def fake_load_bm25_index_from_path(bm25_index_path):
        """
        Input: the argument of load_bm25_index_from_path.
        Output: a placeholder BM25 index.
        What it does: nothing else.
        """
        return "bm25 index"

    def fake_load_faiss_index_from_path(faiss_type, faiss_index_path, embedding_model, nprobe=None):
        """
        Input: the arguments of load_faiss_index_from_path.
        Output: a placeholder FAISS index.
        What it does: records the FAISS type and index path.
        """
        record.loaded_faiss.append((faiss_type, faiss_index_path))
        return "faiss index"

    def fake_load_vectordb_from_path(collection_name, embedding_model, qdrant_url):
        """
        Input: the arguments of load_vectordb_from_path.
        Output: a placeholder vector DB.
        What it does: records the collection name and the Qdrant url.
        """
        record.loaded_vectordbs.append((collection_name, qdrant_url))
        return "vectordb index"

    class FakeRetrieval:
        """
        Stand-in for Retrieval: gives a placeholder result per query without building a reranker.
        """

        def __init__(self, retrieval_args, retrieved_output_path, retrieval_benchmark_args):
            """
            Input: the arguments of Retrieval.
            Output: nothing.
            What it does: nothing; the fake keeps no state.
            """
            return None

        def retrieve(self, query, query_hash, build_hash, chunks, embedding_model, bm25_index, dense_index, dense_index_type):
            """
            Input: the arguments of retrieve.
            Output: a placeholder retrieved result with its hash and path.
            What it does: records the query hash, build hash and dense index type.
            """
            record.retrieve_calls.append((query_hash, build_hash, dense_index_type))
            return types.SimpleNamespace(chunks=[types.SimpleNamespace(chunk_id="d1_0", chunk_texts="text")]), f"{build_hash}_{query_hash}", f"retrieved/{build_hash}_{query_hash}.json"

    class FakeRetrievalEvaluation:
        """
        Stand-in for RetrievalEvaluation: gives one fixed eval.
        """

        def __init__(self, rerank_top_k):
            """
            Input: rerank_top_k.
            Output: nothing.
            What it does: keeps rerank_top_k, which the trace reads.
            """
            self.rerank_top_k = rerank_top_k

        def evaluate(self, retrieved, eval_sample, build_chunks):
            """
            Input: the arguments of evaluate.
            Output: a RetrievedEval with fixed scores.
            What it does: nothing else.
            """
            chunk_level = ChunkEval(hit=1, precision=0.5, passage_recall=1.0, mrr=1.0, ndcg=1.0, first_relevant_rank=1)
            doc_level = LevelEval(hit=1, precision=1.0, recall=1.0, mrr=1.0, ndcg=1.0, first_relevant_rank=1)
            return RetrievedEval(chunk_level=chunk_level, doc_level=doc_level)

    def fake_rank_setups(setups, n_top_setups, output_path, dataset_name):
        """
        Input: the arguments of rank_setups.
        Output: a list of one placeholder best setup path.
        What it does: records the setups, n_top_setups, the output path and the dataset name.
        """
        record.ranked_calls.append((list(setups), n_top_setups, output_path, dataset_name))
        record.setups = list(setups)
        return ["best setup path"]

    monkeypatch.setattr(run_benchmark_module, "load_eval_dataset", fake_load_eval_dataset)
    monkeypatch.setattr(run_benchmark_module, "QueryTransformation", FakeQueryTransformation)
    monkeypatch.setattr(run_benchmark_module, "load_build_manifests", fake_load_build_manifests)
    monkeypatch.setattr(run_benchmark_module, "load_chunks", fake_load_chunks)
    monkeypatch.setattr(run_benchmark_module, "make_embedding_model", fake_make_embedding_model)
    monkeypatch.setattr(run_benchmark_module, "load_bm25_index_from_path", fake_load_bm25_index_from_path)
    monkeypatch.setattr(run_benchmark_module, "load_faiss_index_from_path", fake_load_faiss_index_from_path)
    monkeypatch.setattr(run_benchmark_module, "load_vectordb_from_path", fake_load_vectordb_from_path)
    monkeypatch.setattr(run_benchmark_module, "Retrieval", FakeRetrieval)
    monkeypatch.setattr(run_benchmark_module, "RetrievalEvaluation", FakeRetrievalEvaluation)
    monkeypatch.setattr(run_benchmark_module, "rank_setups", fake_rank_setups)
    return record


def prepare_run(tmp_path, monkeypatch, manifests, eval_samples, metadata_dataset_name="dataset", query_types=None, reranking=None, n_top_setups=2):
    """
    Input: tmp_path; monkeypatch; manifests; eval_samples; metadata_dataset_name, the dataset name saved in the eval
    metadata; query_types; reranking; n_top_setups.
    Output: (record, args), the BenchmarkRecord of the fakes and the parsed args to run with.
    What it does: saves the manifest and eval metadata files, installs the fakes and builds the args.
    """
    monkeypatch.chdir(tmp_path)
    record = use_fake_benchmark_steps(monkeypatch, manifests, eval_samples)
    manifest_path = save_manifest_file(tmp_path, manifests)
    metadata_path = save_eval_dataset_metadata(tmp_path, metadata_dataset_name)
    args = make_parsed_args(tmp_path, manifest_path, metadata_path, query_types, reranking, n_top_setups)
    return record, args


def run_all_benchmark_steps(args):
    """
    Input: args, the parsed args of the benchmark config.
    Output: the best setup paths run_benchmark returned.
    What it does: calls the four benchmark steps in the order the main block does: the build manifests, the eval
    samples, the queries and the benchmark.
    """
    build_manifests, dataset_name = run_benchmark_module.load_build_manifest_for_benchmark(args)
    eval_samples = run_benchmark_module.load_eval_samples_for_benchmark(args, dataset_name)
    queries_by_eval_sample_id, query_output_path, query_llm_args, query_benchmark_args = run_benchmark_module.load_queries(
        args, eval_samples
    )
    return run_benchmark_module.run_benchmark(
        args,
        build_manifests,
        dataset_name,
        eval_samples,
        queries_by_eval_sample_id,
        query_output_path,
        query_llm_args,
        query_benchmark_args,
    )


# ---------- the inputs ----------


def test_run_benchmark_raises_when_the_dataset_names_differ(tmp_path, monkeypatch):
    """
    Input: a manifest of dataset "dataset" and eval dataset metadata of dataset "other-dataset".
    Output: ValueError, and what was loaded.
    What it does: checks the benchmark stops before loading the eval dataset.
    """
    manifests = [make_manifest("build1", "dataset", True, False)]
    record, args = prepare_run(tmp_path, monkeypatch, manifests, make_eval_samples(1), metadata_dataset_name="other-dataset")

    with pytest.raises(ValueError, match="other-dataset"):
        run_all_benchmark_steps(args)

    assert record.loaded_eval_datasets == []


def test_run_benchmark_raises_when_there_is_no_saved_eval_dataset(tmp_path, monkeypatch):
    """
    Input: a load_eval_dataset that finds no saved eval dataset.
    Output: FileNotFoundError, and what was made.
    What it does: checks the benchmark stops before making any query.
    """
    manifests = [make_manifest("build1", "dataset", True, False)]
    record, args = prepare_run(tmp_path, monkeypatch, manifests, None)

    with pytest.raises(FileNotFoundError, match="eval_dataset.sh"):
        run_all_benchmark_steps(args)

    assert record.query_batch_calls == []


# ---------- the query types ----------


def test_run_benchmark_raises_when_query_types_is_empty(tmp_path, monkeypatch):
    """
    Input: query_types [].
    Output: ValueError.
    What it does: checks the benchmark refuses a run with no query type.
    """
    manifests = [make_manifest("build1", "dataset", True, False)]
    record, args = prepare_run(tmp_path, monkeypatch, manifests, make_eval_samples(1), query_types=[])
    # An empty list cannot be given as a flag value to argparse, so it is set on the parsed args
    args.query_types = []

    with pytest.raises(ValueError, match="query_types is empty"):
        run_all_benchmark_steps(args)

    assert record.query_batch_calls == []


def test_run_benchmark_raises_when_query_types_has_no_original(tmp_path, monkeypatch):
    """
    Input: query_types ["rewritten"].
    Output: ValueError.
    What it does: checks original must always be one of the query types.
    """
    manifests = [make_manifest("build1", "dataset", True, False)]
    record, args = prepare_run(tmp_path, monkeypatch, manifests, make_eval_samples(1), query_types=[constants.REWRITTEN_QUERY])

    with pytest.raises(ValueError, match="original"):
        run_all_benchmark_steps(args)

    assert record.query_batch_calls == []


def test_run_benchmark_makes_the_queries_of_every_query_type(tmp_path, monkeypatch):
    """
    Input: two query types and two eval samples.
    Output: what the query fakes were given.
    What it does: checks one QueryTransformation is made per query type, each is given every eval sample id and
    question, and the queries are saved in {output_path}/queries.
    """
    manifests = [make_manifest("build1", "dataset", True, False)]
    query_types = [constants.ORIGINAL_QUERY, constants.REWRITTEN_QUERY]
    record, args = prepare_run(tmp_path, monkeypatch, manifests, make_eval_samples(2), query_types=query_types)

    run_all_benchmark_steps(args)

    made_query_types = []
    for query_args in record.query_args_list:
        made_query_types.append(query_args.query_type)
    assert made_query_types == [constants.ORIGINAL_QUERY, constants.REWRITTEN_QUERY]
    assert record.query_output_paths == [os.path.join(str(tmp_path), "queries"), os.path.join(str(tmp_path), "queries")]
    assert record.query_batch_calls == [
        (constants.ORIGINAL_QUERY, ["eval_0", "eval_1"], ["Question 0?", "Question 1?"]),
        (constants.REWRITTEN_QUERY, ["eval_0", "eval_1"], ["Question 0?", "Question 1?"]),
    ]


# ---------- the build setups ----------


def test_run_benchmark_loads_faiss_for_a_faiss_build_and_the_vectordb_for_a_vectordb_build(tmp_path, monkeypatch):
    """
    Input: one build with only a FAISS index and one with only a vector DB.
    Output: what the loaders were given and the dense index type of each retrieve call.
    What it does: checks each build loads only its own dense index, from the manifest's path, and retrieves with the
    matching dense index type.
    """
    manifests = [
        make_manifest("build_faiss", "dataset", True, False),
        make_manifest("build_vectordb", "dataset", False, True),
    ]
    record, args = prepare_run(tmp_path, monkeypatch, manifests, make_eval_samples(1))

    run_all_benchmark_steps(args)

    assert record.loaded_faiss == [("faiss_flatip", "out/indexes/faiss_build_faiss")]
    assert record.loaded_vectordbs == [("qdrant_build_vectordb", QDRANT_URL)]
    assert record.retrieve_calls == [
        ("original_eval_0", "build_faiss", "FAISS"),
        ("original_eval_0", "build_vectordb", "VECTORDB"),
    ]


def test_run_benchmark_loads_the_chunks_of_each_build_from_the_manifest(tmp_path, monkeypatch):
    """
    Input: two builds.
    Output: what load_chunks was given.
    What it does: checks the chunks of each build are loaded from the manifest's chunk path and chunk hash.
    """
    manifests = [
        make_manifest("build1", "dataset", True, False),
        make_manifest("build2", "dataset", True, False),
    ]
    record, args = prepare_run(tmp_path, monkeypatch, manifests, make_eval_samples(1))

    run_all_benchmark_steps(args)

    assert record.loaded_chunks == [
        ("out/chunks/build1", "chunkhash_build1"),
        ("out/chunks/build2", "chunkhash_build2"),
    ]


def test_run_benchmark_raises_when_the_chunks_are_missing(tmp_path, monkeypatch):
    """
    Input: a load_chunks that finds no saved chunks.
    Output: FileNotFoundError, and what was retrieved.
    What it does: checks the benchmark stops and tells the user to run the build first.
    """
    manifests = [make_manifest("build1", "dataset", True, False)]
    record, args = prepare_run(tmp_path, monkeypatch, manifests, make_eval_samples(1))
    record.chunks_missing = True

    with pytest.raises(FileNotFoundError, match="build.sh"):
        run_all_benchmark_steps(args)

    assert record.retrieve_calls == []


# ---------- the setups ----------


def test_run_benchmark_makes_one_setup_per_build_reranking_query_type_and_eval_sample(tmp_path, monkeypatch):
    """
    Input: two builds, reranking true and false, two query types and two eval samples, one query each.
    Output: the setups rank_setups was given.
    What it does: checks the list holds one Setup per combination, in the order of the loops.
    """
    manifests = [
        make_manifest("build1", "dataset", True, False),
        make_manifest("build2", "dataset", False, True),
    ]
    query_types = [constants.ORIGINAL_QUERY, constants.REWRITTEN_QUERY]
    record, args = prepare_run(
        tmp_path, monkeypatch, manifests, make_eval_samples(2), query_types=query_types, reranking=["true", "false"],
    )

    run_all_benchmark_steps(args)

    assert len(record.setups) == 2 * 2 * 2 * 2
    assert record.setups[0].build_hash == "build1"
    assert record.setups[0].retrieval_args.reranking is True
    assert record.setups[0].query_args.query_type == constants.ORIGINAL_QUERY
    assert record.setups[-1].build_hash == "build2"
    assert record.setups[-1].retrieval_args.reranking is False
    assert record.setups[-1].query_args.query_type == constants.REWRITTEN_QUERY


def test_run_benchmark_fills_each_setup_from_the_manifest_and_the_paths(tmp_path, monkeypatch):
    """
    Input: one FAISS build with reranking false and the original query type.
    Output: the one Setup rank_setups was given.
    What it does: checks every field of the setup comes from the manifest, the args or the benchmark's folders, and the
    setup hash is the one paths.get_setup_hash gives.
    """
    manifest = make_manifest("build1", "dataset", True, False)
    record, args = prepare_run(tmp_path, monkeypatch, [manifest], make_eval_samples(1))

    run_all_benchmark_steps(args)

    setup = record.setups[0]
    assert len(record.setups) == 1
    assert setup.build_hash == "build1"
    assert setup.embedder_args == manifest.embedder
    assert setup.chunk_hash == "chunkhash_build1"
    assert setup.chunk_path == "out/chunks/build1"
    assert setup.bm25_index_path == "out/indexes/bm25_build1"
    assert setup.dense_index_type == "FAISS"
    assert setup.faiss_args == FaissArgs(faiss_type="faiss_flatip", index_path="out/indexes/faiss_build1", nprobe=8)
    assert setup.vectordb_args is None
    assert setup.query_output_path == os.path.join(str(tmp_path), "queries")
    assert setup.retrieved_output_path == os.path.join(str(tmp_path), "retrieved")
    assert setup.retrieved_eval.chunk_level.passage_recall == 1.0
    assert setup.retrieved_eval.doc_level.precision == 1.0
    assert setup.question_id == "eval_0"
    assert setup.setup_hash == paths.get_setup_hash(setup.build_hash, setup.query_args, setup.retrieval_args)


def test_run_benchmark_gives_every_query_of_one_setup_the_same_setup_hash(tmp_path, monkeypatch):
    """
    Input: one build, one reranking value, one query type and two eval samples.
    Output: the setups rank_setups was given.
    What it does: checks the two queries of the one setup have the same setup hash.
    """
    manifests = [make_manifest("build1", "dataset", True, False)]
    record, args = prepare_run(tmp_path, monkeypatch, manifests, make_eval_samples(2))

    run_all_benchmark_steps(args)

    assert len(record.setups) == 2
    assert record.setups[0].setup_hash == record.setups[1].setup_hash


def test_run_benchmark_skips_a_hyde_query_the_llm_refused_to_write(tmp_path, monkeypatch):
    """
    Input: query types original and hyde, and a HyDE LLM that answers "I don't know".
    Output: the setups and the retrieve calls.
    What it does: checks the refused HyDE query is not searched, and its setup still scores the question.
    """
    manifests = [make_manifest("build1", "dataset", True, False)]
    query_types = [constants.ORIGINAL_QUERY, constants.HYDE_QUERY]
    record, args = prepare_run(tmp_path, monkeypatch, manifests, make_eval_samples(1), query_types=query_types)
    record.hyde_refused = True

    run_all_benchmark_steps(args)

    assert record.retrieve_calls == [("original_eval_0", "build1", "FAISS")]
    assert len(record.setups) == 2
    assert record.setups[0].query_args.query_type == constants.ORIGINAL_QUERY


# ---------- the ranking and saving ----------


def test_run_benchmark_ranks_with_n_top_setups_and_returns_the_best_setup_paths(tmp_path, monkeypatch):
    """
    Input: n_top_setups 2.
    Output: what rank_setups was given, and what run_benchmark returned.
    What it does: checks rank_setups gets n_top_setups from the args, the root output path and the dataset name, and
    the best setup paths it gives back are returned.
    """
    manifests = [make_manifest("build1", "dataset", True, False)]
    record, args = prepare_run(tmp_path, monkeypatch, manifests, make_eval_samples(1), n_top_setups=2)

    returned = run_all_benchmark_steps(args)

    assert len(record.ranked_calls) == 1
    ranked_setups, ranked_n_top_setups, ranked_output_path, ranked_dataset_name = record.ranked_calls[0]
    assert ranked_n_top_setups == 2
    assert ranked_output_path == str(tmp_path)
    assert ranked_dataset_name == "dataset"
    assert returned == ["best setup path"]


# ---------- the setup settings ----------


def test_make_setup_benchmark_args_copies_n_top_setups():
    """
    Input: parsed args with n_top_setups 4.
    Output: the SetupBenchmarkArgs.
    What it does: checks n_top_setups is copied from the parsed args.
    """
    parsed_args = argparse.Namespace(n_top_setups=4)

    assert make_setup_benchmark_args(parsed_args).n_top_setups == 4


def test_parse_benchmark_config_reads_n_top_setups_from_the_setup_block(tmp_path, monkeypatch):
    """
    Input: a benchmark config file whose setup block holds n_top_setups 4.
    Output: the parsed args.
    What it does: checks n_top_setups is read from the file as an int.
    """
    config = {
        "inputs": {
            "manifest_path": "m.json", "eval_dataset_metadata_path": "e.json",
            "pipeline_config_path": "p.yaml", "output_path": "outputs/",
        },
        "query": {
            "n_multi_qus": 3, "query_types": ["original"], "query_split": False,
            "val_queries_percentage": 50, "test_queries_percentage": 50,
        },
        "query_llm": {
            "model": "ollama_chat/llama3.1:8b", "max_tokens": 100, "timeout_seconds": 30,
            "ollama_api_base": "http://ollama-test:11434", "ollama_context_length": 32768,
        },
        "retrieval": {"reranking": [True, False], "top_k": 3, "rerank_top_k": 2, "cross_encoder_model": "fake-cross-encoder"},
        "faiss_search": {"nprobe": 8},
        "setup": {"n_top_setups": 4},
        "answer_eval_llm": {"model": "ollama_chat/llama3.1:8b", "max_tokens": 100, "timeout_seconds": 30},
        "ollama": {"api_base": "http://ollama-test:11434", "context_length": 32768},
    }
    config_path = os.path.join(str(tmp_path), "benchmark_config_test.yaml")
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f)
    monkeypatch.setattr(sys, "argv", ["run_benchmark.py", "--config", config_path])

    parsed_args = parse_benchmark_config()

    assert parsed_args.n_top_setups == 4


# ---------- split_queries_for_benchmark ----------


def make_split_inputs(eval_sample_count):
    """
    Input: eval_sample_count, the number of eval samples.
    Output: (eval_samples, queries_by_eval_sample_id).
    What it does: makes placeholder eval samples with ids and, for each id, one placeholder queries entry.
    """
    eval_samples = []
    queries_by_eval_sample_id = {}
    for eval_sample_number in range(eval_sample_count):
        eval_sample_id = f"eval_qna_{eval_sample_number}"
        eval_samples.append(types.SimpleNamespace(id=eval_sample_id))
        queries_by_eval_sample_id[eval_sample_id] = [f"queries of {eval_sample_id}"]
    return eval_samples, queries_by_eval_sample_id


def make_split_args(query_split=True, val_percentage=60, test_percentage=30):
    """
    Input: query_split and the two percentages.
    Output: a QueryBenchmarkArgs with them.
    What it does: fills the query types with original.
    """
    return QueryBenchmarkArgs(
        query_types=[constants.ORIGINAL_QUERY],
        query_split=query_split,
        val_queries_percentage=val_percentage,
        test_queries_percentage=test_percentage
    )


def get_eval_sample_ids(eval_samples):
    """
    Input: eval_samples.
    Output: their ids, in order.
    What it does: lists the ids, so two splits can be compared.
    """
    eval_sample_ids = []
    for eval_sample in eval_samples:
        eval_sample_ids.append(eval_sample.id)
    return eval_sample_ids


def test_split_queries_gives_the_same_disjoint_val_and_test_every_run():
    """
    Input: 10 eval samples, 60 percent val and 30 percent test, split twice.
    Output: the val and test eval samples and queries.
    What it does: checks the counts, that the split is the same every run, that val and test do not overlap and that each
    side holds the queries of its own eval samples.
    """
    eval_samples, queries_by_eval_sample_id = make_split_inputs(10)
    query_benchmark_args = make_split_args(True, 60, 30)

    val_eval_samples, val_queries, test_eval_samples, test_queries = run_benchmark_module.split_queries_for_benchmark(
        query_benchmark_args, eval_samples, queries_by_eval_sample_id
    )
    val_eval_samples_again, val_queries_again, test_eval_samples_again, test_queries_again = run_benchmark_module.split_queries_for_benchmark(
        query_benchmark_args, eval_samples, queries_by_eval_sample_id
    )

    val_ids = get_eval_sample_ids(val_eval_samples)
    test_ids = get_eval_sample_ids(test_eval_samples)
    assert len(val_ids) == 6
    assert len(test_ids) == 3
    assert val_ids == get_eval_sample_ids(val_eval_samples_again)
    assert test_ids == get_eval_sample_ids(test_eval_samples_again)
    assert set(val_ids).isdisjoint(test_ids)
    assert list(val_queries.keys()) == val_ids
    assert list(test_queries.keys()) == test_ids
    assert val_queries[val_ids[0]] == queries_by_eval_sample_id[val_ids[0]]
    assert val_queries == val_queries_again
    assert test_queries == test_queries_again


def test_split_queries_rounds_the_counts_to_whole_numbers():
    """
    Input: 7 eval samples, 50 percent val and 30 percent test.
    Output: the val and test eval samples.
    What it does: checks 3.5 rounds to 4 (the nearest even number) and 2.1 rounds to 2.
    """
    eval_samples, queries_by_eval_sample_id = make_split_inputs(7)
    query_benchmark_args = make_split_args(True, 50, 30)

    val_eval_samples, val_queries, test_eval_samples, test_queries = run_benchmark_module.split_queries_for_benchmark(
        query_benchmark_args, eval_samples, queries_by_eval_sample_id
    )

    assert len(val_eval_samples) == 4
    assert len(test_eval_samples) == 2


def test_split_queries_uses_all_eval_samples_for_both_when_split_is_off():
    """
    Input: 3 eval samples and query_split false, with percentages that would not be valid.
    Output: the val and test eval samples and queries.
    What it does: checks val and test are both all the eval samples and queries, in their order, and the percentages are
    not read.
    """
    eval_samples, queries_by_eval_sample_id = make_split_inputs(3)
    query_benchmark_args = make_split_args(False, 0, 500)

    val_eval_samples, val_queries, test_eval_samples, test_queries = run_benchmark_module.split_queries_for_benchmark(
        query_benchmark_args, eval_samples, queries_by_eval_sample_id
    )

    assert val_eval_samples == eval_samples
    assert test_eval_samples == eval_samples
    assert val_queries == queries_by_eval_sample_id
    assert test_queries == queries_by_eval_sample_id


@pytest.mark.parametrize("val_percentage, test_percentage, eval_sample_count, message", [
    (0, 20, 10, "more than 0"),
    (80, 0, 10, "more than 0"),
    (-5, 20, 10, "more than 0"),
    (80, 30, 10, "more than 100"),
    (80, 20, 2, "at least 1"),
    (10, 50, 4, "at least 1"),
])
def test_split_queries_raises_for_invalid_percentages(val_percentage, test_percentage, eval_sample_count, message):
    """
    Input: percentages that are not above 0, add up to more than 100, or give a count of 0 for the number of eval samples.
    Output: ValueError.
    What it does: checks the split raises and never returns an empty set or reuses an eval sample.
    """
    eval_samples, queries_by_eval_sample_id = make_split_inputs(eval_sample_count)
    query_benchmark_args = make_split_args(True, val_percentage, test_percentage)

    with pytest.raises(ValueError, match=message):
        run_benchmark_module.split_queries_for_benchmark(query_benchmark_args, eval_samples, queries_by_eval_sample_id)


# ---------- the test summary ----------


def make_summary_response(state, seconds, cost, cache_hit):
    """
    Input: state; seconds; cost; cache_hit of the answer LLM.
    Output: a placeholder Response holding only the fields the summary reads.
    What it does: builds one test question's response.
    """
    return types.SimpleNamespace(
        status=types.SimpleNamespace(state=state),
        latency=types.SimpleNamespace(total_seconds=seconds),
        cost_usd=cost,
        answer_model=types.SimpleNamespace(cache_hit=cache_hit),
    )


def test_print_test_summary_prints_the_counts_means_percentiles_and_costs(capsys):
    """
    Input: three responses, one failed and one cached, with their answer evals.
    Output: the printed summary.
    What it does: checks every figure, with the failed question included.
    """
    responses = [
        make_summary_response("successful", 1.0, 0.002, False),
        make_summary_response("successful", 2.0, 0.004, True),
        make_summary_response("failed", 6.0, 0.0, False),
    ]
    answer_evals = [
        types.SimpleNamespace(scores={"correctness": 1.0, "faithfulness": 0.5}),
        types.SimpleNamespace(scores={"correctness": 0.5, "faithfulness": 1.0}),
        types.SimpleNamespace(scores={"correctness": 0.0, "faithfulness": 0.0}),
    ]

    run_benchmark_module.print_test_summary("best.json", responses, answer_evals)

    output = capsys.readouterr().out
    assert "Test summary : best.json" in output
    assert "questions : 3 (successful 2, failed 1, answers from cache 1)" in output
    assert "correctness : mean 0.5000" in output
    assert "faithfulness : mean 0.5000" in output
    assert "latency : mean 3.0000 s, p50 2.0000 s, p95 5.6000 s" in output
    assert "cost per question : mean $0.002000" in output
    assert "total cost : $0.006000" in output


def test_print_test_summary_handles_one_question_and_none(capsys):
    """
    Input: one response, then none.
    Output: the printed text.
    What it does: checks one question gives its own latency as p95, and none prints a message.
    """
    run_benchmark_module.print_test_summary(
        "best.json", [make_summary_response("successful", 1.5, 0.0, False)], [types.SimpleNamespace(scores={"relevance": 1.0})]
    )
    assert "p50 1.5000 s, p95 1.5000 s" in capsys.readouterr().out

    run_benchmark_module.print_test_summary("best.json", [], [])
    assert "No test questions." in capsys.readouterr().out
