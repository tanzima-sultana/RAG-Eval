"""
test_setup_ranking.py

Tests for evaluation.setup_ranking on small hand-built setups: grouping by setup hash, the means, the order, the top n
and the saved files, and for the setup paths and hash.
"""

import json
import os

import pytest

from common import paths
from common.args import EmbedderArgs
from common.args import QueryArgs
from common.args import QueryLLMArgs
from common.args import RetrievalArgs
from evaluation.setup_ranking import rank_setups
from schema.retrieved_eval import ChunkEval
from schema.retrieved_eval import LevelEval
from schema.retrieved_eval import RetrievedEval
from schema.setup import Setup


def make_query_args(query_type="original"):
    """
    Input: query_type.
    Output: a QueryArgs of that query type with an Ollama query LLM.
    What it does: builds the query settings of one setup.
    """
    query_llm_args = QueryLLMArgs(
        llm_model="ollama_chat/llama3.1:8b",
        max_tokens=100,
        timeout_seconds=30,
        ollama_api_base="http://ollama-test:11434",
        ollama_context_length=32768,
    )
    return QueryArgs(query_llm_args=query_llm_args, query_type=query_type, n_multi_qus=3)


def make_retrieval_args(reranking=False):
    """
    Input: reranking.
    Output: a RetrievalArgs with top_k 20, rerank_top_k 5 and a test cross-encoder.
    What it does: builds the retrieval settings of one setup.
    """
    return RetrievalArgs(reranking=reranking, top_k=20, rerank_top_k=5, cross_encoder_model="fake-cross-encoder")


def make_setup(setup_hash, recall, mrr, reranking=False, ndcg=0.5, doc_hit=1, question_id="q1"):
    """
    Input: setup_hash; recall (passage recall), mrr and ndcg of the one question; reranking; doc_hit; question_id.
    Output: a Setup holding the RetrievedEval of one query.
    What it does: builds one entry of the list the benchmark ranks. The ranking sorts by recall, ndcg
    and doc_hit, the other fields are fixed test values.
    """
    chunk_level = ChunkEval(
        hit=1,
        precision=0.0,
        passage_recall=recall,
        mrr=mrr,
        ndcg=ndcg,
        first_relevant_rank=1,
    )
    doc_level = LevelEval(
        hit=doc_hit,
        precision=0.0,
        recall=0.0,
        mrr=1.0,
        ndcg=0.5,
        first_relevant_rank=1,
    )
    retrieved_eval = RetrievedEval(chunk_level=chunk_level, doc_level=doc_level)
    embedder_args = EmbedderArgs(
        embedding_provider="huggingface",
        model_name="fake-model",
        batch_size=4,
        normalize_embeddings=True,
    )
    return Setup(
        setup_hash=setup_hash,
        build_hash="testbuildhash",
        embedder_args=embedder_args,
        chunk_hash="testchunkhash",
        chunk_path="out/chunks/chunks_test",
        bm25_index_path="out/indexes/bm25_test",
        dense_index_type="FAISS",
        faiss_args=None,
        vectordb_args=None,
        query_args=make_query_args(),
        query_output_path="out/queries",
        retrieval_args=make_retrieval_args(reranking),
        retrieved_output_path="out/retrieved",
        retrieved_eval=retrieved_eval,
        question_id=question_id,
    )


# ---------- rank_setups ----------


def get_setup_hashes(best_setup_paths):
    """
    Input: best_setup_paths, the file paths rank_setups returned.
    Output: the setup hash of each file, in the same order.
    What it does: takes the file name of each path without its .json ending, which is the setup hash, so a test can
    compare the order.
    """
    setup_hashes = []
    for best_setup_path in best_setup_paths:
        file_name = os.path.basename(best_setup_path)
        setup_hashes.append(os.path.splitext(file_name)[0])
    return setup_hashes


def test_rank_setups_ranks_by_mean_recall_over_the_queries(tmp_path):
    """
    Input: three setups with two queries each.
    Output: the top setups.
    What it does: checks each setup is scored by the mean over its queries, not by one query, and the best comes first.
    """
    setups = [
        # flat: one perfect query, one miss, mean recall 0.5
        make_setup("flat", 1.0, 1.0),
        make_setup("flat", 0.0, 0.0, question_id="q2"),
        # hnsw: mean recall 0.7
        make_setup("hnsw", 0.6, 0.5),
        make_setup("hnsw", 0.8, 0.5, question_id="q2"),
        # qdrant: mean recall 0.3
        make_setup("qdrant", 0.3, 1.0),
        make_setup("qdrant", 0.3, 1.0, question_id="q2"),
    ]

    top_setups = rank_setups(setups, 3, str(tmp_path), "dataset")

    assert get_setup_hashes(top_setups) == ["hnsw", "flat", "qdrant"]


def test_rank_setups_returns_the_paths_of_the_saved_files_best_first(tmp_path):
    """
    Input: two setups, one query each.
    Output: the returned paths.
    What it does: checks what comes back are the paths of the saved files, best first, and the files exist.
    """
    setups = [make_setup("first", 0.1, 0.5), make_setup("second", 0.9, 0.5)]

    best_setup_paths = rank_setups(setups, 2, str(tmp_path), "dataset")

    setup_folder = os.path.join(str(tmp_path), "dataset", "setup")
    assert best_setup_paths == [
        os.path.join(setup_folder, "second.json"),
        os.path.join(setup_folder, "first.json"),
    ]
    for best_setup_path in best_setup_paths:
        assert os.path.exists(best_setup_path)


def test_rank_setups_breaks_equal_recall_by_ndcg(tmp_path):
    """
    Input: two setups with the same passage recall and different nDCG.
    Output: the top setups.
    What it does: checks the higher nDCG wins.
    """
    setups = [
        make_setup("low_ndcg", 0.5, 0.5, ndcg=0.2),
        make_setup("high_ndcg", 0.5, 0.5, ndcg=0.9),
    ]

    top_setups = rank_setups(setups, 2, str(tmp_path), "dataset")

    assert get_setup_hashes(top_setups) == ["high_ndcg", "low_ndcg"]


def test_rank_setups_breaks_equal_recall_and_ndcg_by_doc_hit(tmp_path):
    """
    Input: two setups with the same passage recall and nDCG, one with a doc hit.
    Output: the top setups.
    What it does: checks the doc hit wins.
    """
    setups = [
        make_setup("doc_miss", 0.5, 0.9, doc_hit=0),
        make_setup("doc_hit", 0.5, 0.2, doc_hit=1),
    ]

    top_setups = rank_setups(setups, 2, str(tmp_path), "dataset")

    assert get_setup_hashes(top_setups) == ["doc_hit", "doc_miss"]


def test_rank_setups_marks_ties_with_the_best_setup(tmp_path):
    """
    Input: 30 questions; a best setup, one equal to it on all but one question and one that misses them all.
    Output: the saved file of the best setup.
    What it does: checks the near equal setup is tied and the clearly worse one is not.
    """
    setups = []
    for number in range(30):
        question_id = f"q{number}"
        near_recall = 1.0
        if number == 0:
            near_recall = 0.0
        setups.append(make_setup("best", 1.0, 1.0, question_id=question_id))
        setups.append(make_setup("near", near_recall, 1.0, question_id=question_id))
        setups.append(make_setup("worse", 0.0, 0.0, question_id=question_id))

    best_setup_paths = rank_setups(setups, 1, str(tmp_path), "dataset")

    with open(best_setup_paths[0], encoding="utf-8") as f:
        saved_dict = json.load(f)
    assert saved_dict["tied_setup_hashes"] == ["near"]
    assert saved_dict["confidence_intervals"]["passage_recall"] == [1.0, 1.0]


def test_rank_setups_ranks_plain_and_reranked_together(tmp_path):
    """
    Input: a plain and a reranked setup, the reranked one scoring lower.
    Output: the top setup.
    What it does: checks reranked setups are not kept just for being reranked; only the better score is kept.
    """
    setups = [
        make_setup("plain", 0.8, 0.5, reranking=False),
        make_setup("reranked", 0.6, 0.9, reranking=True),
    ]

    top_setups = rank_setups(setups, 1, str(tmp_path), "dataset")

    assert get_setup_hashes(top_setups) == ["plain"]


def test_rank_setups_keeps_all_when_there_are_fewer_than_n(tmp_path, capsys):
    """
    Input: two setups and n_top_setups 3.
    Output: the top setups and what was printed.
    What it does: checks both are kept and the ranking is printed.
    """
    setups = [
        make_setup("first", 0.9, 0.5),
        make_setup("second", 0.1, 0.5),
    ]

    top_setups = rank_setups(setups, 3, str(tmp_path), "dataset")

    assert len(top_setups) == 2
    assert "Setups ranked : 2, kept : 2" in capsys.readouterr().out


def test_rank_setups_raises_when_n_is_below_one(tmp_path):
    """
    Input: n_top_setups 0.
    Output: ValueError.
    What it does: checks an n that keeps nothing is refused.
    """
    with pytest.raises(ValueError, match="n_top_setups"):
        rank_setups([], 0, str(tmp_path), "dataset")


# ---------- the saved files ----------


def test_rank_setups_saves_one_file_per_top_setup(tmp_path):
    """
    Input: three setups and n_top_setups 3.
    Output: the files in {output_path}/{dataset_name}/setup.
    What it does: checks three files appear, each named by its setup hash.
    """
    setups = [
        make_setup("aaa", 0.9, 0.5),
        make_setup("bbb", 0.6, 0.5),
        make_setup("ccc", 0.3, 0.5),
    ]

    rank_setups(setups, 3, str(tmp_path), "dataset")

    setup_folder = os.path.join(str(tmp_path), "dataset", "setup")
    assert sorted(os.listdir(setup_folder)) == ["aaa.json", "bbb.json", "ccc.json"]


def test_rank_setups_saves_only_the_top_n(tmp_path):
    """
    Input: three setups and n_top_setups 2.
    Output: the files in the setup folder.
    What it does: checks only the two best setups are saved.
    """
    setups = [
        make_setup("aaa", 0.9, 0.5),
        make_setup("bbb", 0.6, 0.5),
        make_setup("ccc", 0.3, 0.5),
    ]

    rank_setups(setups, 2, str(tmp_path), "dataset")

    setup_folder = os.path.join(str(tmp_path), "dataset", "setup")
    assert sorted(os.listdir(setup_folder)) == ["aaa.json", "bbb.json"]


def test_rank_setups_saves_rank_scores_and_setup_without_the_retrieved_eval(tmp_path):
    """
    Input: two top setups saved, the second with two queries.
    Output: the saved file of the second.
    What it does: checks the file holds its rank, query count, the chunk level and doc level means and its setup with
    the setup hash, and does not hold the per-query retrieved eval.
    """
    setups = [
        make_setup("aaa", 0.9, 0.5),
        make_setup("bbb", 0.6, 0.4),
        make_setup("bbb", 0.4, 0.2, question_id="q2"),
    ]

    rank_setups(setups, 2, str(tmp_path), "dataset")

    saved_file_path = paths.get_setup_file_path(paths.get_setup_path(str(tmp_path), "dataset"), "bbb")
    with open(saved_file_path, encoding="utf-8") as f:
        saved_dict = json.load(f)
    assert saved_dict["dataset_name"] == "dataset"
    assert saved_dict["rank"] == 2
    assert saved_dict["queries_count"] == 2
    assert saved_dict["mean_passage_recall"] == pytest.approx(0.5)
    assert saved_dict["mean_chunk_mrr"] == pytest.approx(0.3)
    assert saved_dict["mean_chunk_ndcg"] == pytest.approx(0.5)
    assert saved_dict["mean_chunk_hit"] == pytest.approx(1.0)
    assert saved_dict["mean_chunk_precision"] == pytest.approx(0.0)
    assert saved_dict["mean_chunk_first_relevant_rank"] == pytest.approx(1.0)
    assert saved_dict["mean_doc_recall"] == pytest.approx(0.0)
    assert "question_id" not in saved_dict["setup"]
    assert saved_dict["mean_doc_mrr"] == pytest.approx(1.0)
    assert saved_dict["mean_doc_ndcg"] == pytest.approx(0.5)
    assert saved_dict["mean_doc_hit"] == pytest.approx(1.0)
    assert saved_dict["mean_doc_precision"] == pytest.approx(0.0)
    assert saved_dict["mean_doc_first_relevant_rank"] == pytest.approx(1.0)
    assert saved_dict["setup"]["setup_hash"] == "bbb"
    assert saved_dict["setup"]["build_hash"] == "testbuildhash"
    assert "retrieved_eval" not in saved_dict["setup"]


def test_rank_setups_leaves_no_temporary_file(tmp_path):
    """
    Input: one top setup saved.
    Output: the files in the setup folder.
    What it does: checks the temporary file the save writes through is gone.
    """
    rank_setups([make_setup("aaa", 0.9, 0.5)], 1, str(tmp_path), "dataset")

    setup_folder = os.path.join(str(tmp_path), "dataset", "setup")
    assert os.listdir(setup_folder) == ["aaa.json"]


# ---------- setup paths and hash ----------


def test_setup_paths_build_the_dataset_setup_folder_and_file():
    """
    Input: an output path, a dataset name and a setup hash.
    Output: the setup folder and the setup file path.
    What it does: checks the folder is {output_path}/{dataset_name}/setup and the file is {setup_hash}.json in it.
    """
    setup_path = paths.get_setup_path("out", "dataset")

    assert setup_path == os.path.join("out", "dataset", "setup")
    assert paths.get_setup_file_path(setup_path, "abc") == os.path.join("out", "dataset", "setup", "abc.json")


def test_get_setup_hash_changes_with_reranking_query_type_and_build_hash():
    """
    Input: the same inputs twice, then each of reranking, query type and build hash changed.
    Output: the setup hashes.
    What it does: checks the same inputs give the same hash and each change gives a different one.
    """
    base_hash = paths.get_setup_hash("build1", make_query_args("original"), make_retrieval_args(False))

    assert base_hash == paths.get_setup_hash("build1", make_query_args("original"), make_retrieval_args(False))
    assert base_hash != paths.get_setup_hash("build1", make_query_args("original"), make_retrieval_args(True))
    assert base_hash != paths.get_setup_hash("build1", make_query_args("rewritten"), make_retrieval_args(False))
    assert base_hash != paths.get_setup_hash("build2", make_query_args("original"), make_retrieval_args(False))
