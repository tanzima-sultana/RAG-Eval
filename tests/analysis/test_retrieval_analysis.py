"""
test_retrieval_analysis.py

Tests for analysis.retrieval_analysis on small hand-built setups: what is printed for the meaning of the metrics, the
overall means, the means for each choice, the row of every setup and the best setups.
"""

from analysis.retrieval_analysis import RetrievalAnalysis
from common.args import EmbedderArgs
from common.args import FaissArgs
from common.args import QueryArgs
from common.args import QueryLLMArgs
from common.args import RetrievalArgs
from schema.retrieved_eval import RetrievedEval
from schema.setup import Setup


def make_setup(setup_hash, recall, mrr, query_type="original", reranking=False, dense_index_type="FAISS", hit=1):
    """
    Input: setup_hash; recall and mrr, the scores of the one query; query_type; reranking; dense_index_type; hit.
    Output: a Setup holding the RetrievedEval of one query.
    What it does: builds one entry of the list the benchmark analyzes. Precision is 0.25 and nDCG is 0.5 for every entry.
    """
    retrieved_eval = RetrievedEval(hit=hit, precision=0.25, recall=recall, mrr=mrr, ndcg=0.5, first_relevant_rank=1)
    query_llm_args = QueryLLMArgs(
        llm_model="ollama_chat/llama3.1:8b", max_tokens=100, timeout_seconds=30,
        ollama_api_base="http://ollama-test:11434", ollama_context_length=32768,
    )
    faiss_args = None
    if dense_index_type == "FAISS":
        faiss_args = FaissArgs(faiss_type="faiss_flatip", index_path="out/indexes/faiss_flatip_test")
    return Setup(
        setup_hash=setup_hash,
        build_hash="testbuild",
        embedder_args=EmbedderArgs(embedding_provider="huggingface", model_name="fake-model", batch_size=4, normalize_embeddings=True),
        chunk_hash="testchunk",
        chunk_path="out/chunks/chunks_test",
        bm25_index_path="out/indexes/bm25_test",
        dense_index_type=dense_index_type,
        faiss_args=faiss_args,
        vectordb_args=None,
        query_args=QueryArgs(query_llm_args=query_llm_args, query_type=query_type, n_multi_qus=3),
        query_output_path="out/queries",
        retrieval_args=RetrievalArgs(reranking=reranking, top_k=20, rerank_top_k=5, cross_encoder_model="fake-cross-encoder"),
        retrieved_output_path="out/retrieved",
        retrieved_eval=retrieved_eval,
    )


def analyze_and_read(capsys, setups, best_setup_paths):
    """
    Input: capsys; setups; best_setup_paths.
    Output: what the analysis printed.
    What it does: runs the analysis and returns its output text.
    """
    RetrievalAnalysis().analyze(setups, best_setup_paths)
    return capsys.readouterr().out


def test_analyze_prints_what_each_metric_means(capsys):
    """
    Input: one setup entry.
    Output: the printed text.
    What it does: checks every metric is named with its meaning.
    """
    output = analyze_and_read(capsys, [make_setup("a", 1.0, 1.0)], [])

    for metric_name in ["hit", "precision", "recall", "mrr", "ndcg"]:
        assert f"  {metric_name} : " in output


def test_analyze_prints_the_overall_means(capsys):
    """
    Input: two entries with a recall of 1.0 and 0.5.
    Output: the printed text.
    What it does: checks the number of entries and the means over both.
    """
    output = analyze_and_read(capsys, [make_setup("a", 1.0, 1.0), make_setup("b", 0.5, 0.25)], [])

    assert "Overall : 2 retrieved queries" in output
    assert "hit 1.0000, precision 0.2500, recall 0.7500, mrr 0.6250, ndcg 0.5000" in output


def test_analyze_prints_the_means_of_each_choice(capsys):
    """
    Input: four entries with two query types, two reranking values and the dense index FAISS and the vector DB.
    Output: the printed text.
    What it does: checks each group is named in words, with its number of entries and its mean recall.
    """
    setups = [
        make_setup("a", 1.0, 1.0, query_type="original", reranking=False, dense_index_type="FAISS"),
        make_setup("b", 0.5, 1.0, query_type="original", reranking=True, dense_index_type="VECTORDB"),
        make_setup("c", 0.0, 1.0, query_type="hyde", reranking=False, dense_index_type="FAISS"),
        make_setup("d", 0.5, 1.0, query_type="hyde", reranking=True, dense_index_type="FAISS"),
    ]

    output = analyze_and_read(capsys, setups, [])

    assert "original (2 retrieved queries)\n    hit 1.0000, precision 0.2500, recall 0.7500" in output
    assert "hyde (2 retrieved queries)\n    hit 1.0000, precision 0.2500, recall 0.2500" in output
    assert "reranking off (2 retrieved queries)" in output
    assert "reranking on (2 retrieved queries)" in output
    assert "faiss_flatip (3 retrieved queries)" in output
    assert "vectordb (1 retrieved queries)" in output


def test_analyze_prints_a_row_for_every_setup_best_first_with_the_best_marked(capsys):
    """
    Input: three setups, one with two entries, the best one named by its saved file.
    Output: the printed text.
    What it does: checks every setup has a row ranked by mean recall then mean MRR, the entries of one setup are averaged
    into one row, and only the best one is marked.
    """
    setups = [
        make_setup("low", 0.2, 0.2),
        make_setup("high", 1.0, 0.5),
        make_setup("high", 0.5, 0.5),
        make_setup("tie_better_mrr", 0.75, 0.9),
    ]

    output = analyze_and_read(capsys, setups, ["out/dataset/setup/tie_better_mrr.json"])

    all_setups_part = output.split("All setups : 3")[1].split("Best setups : 1")[0]
    row_lines = []
    for line in all_setups_part.split("\n"):
        if line.strip().startswith(("1 ", "2 ", "3 ")):
            row_lines.append(line)
    assert len(row_lines) == 3
    assert row_lines[0].split()[1] == "best"
    assert row_lines[0].split()[-3:-1] == ["0.7500", "0.9000"]
    assert "best" not in row_lines[1]
    assert row_lines[1].split()[-3:-1] == ["0.7500", "0.5000"]
    assert row_lines[1].split()[-6] == "2"
    assert "best" not in row_lines[2]
    assert row_lines[2].split()[-3:-1] == ["0.2000", "0.2000"]


def test_analyze_prints_the_best_setups_under_the_overall_means(capsys):
    """
    Input: two setups, the better one named as the best.
    Output: the printed text.
    What it does: checks the best part holds the overall row and only the best setup's row.
    """
    setups = [make_setup("good", 1.0, 1.0), make_setup("bad", 0.0, 0.0)]

    output = analyze_and_read(capsys, setups, ["out/dataset/setup/good.json"])

    best_part = output.split("Best setups : 1")[1]
    assert "overall" in best_part
    assert best_part.count("best") == 1
    assert "1.0000" in best_part


def test_analyze_prints_a_message_for_no_entries(capsys):
    """
    Input: an empty list of setups.
    Output: the printed text.
    What it does: checks nothing fails and a message is printed.
    """
    output = analyze_and_read(capsys, [], [])

    assert "No retrieved queries to analyze." in output
