"""
test_retrieval_evaluation.py

Tests for evaluation.retrieval_evaluation on small hand-built results, at chunk level.
"""

import math

from evaluation.retrieval_evaluation import RetrievalEvaluation
from schema.chunk import Chunk
from schema.eval_sample import EvalSample
from schema.retrieved import Retrieved


def make_eval_sample(doc_ids, context):
    """
    Input: doc_ids, the eval sample docs; context, its context passages.
    Output: an EvalSample with id q1.
    What it does: builds one eval question with placeholder text fields.
    """
    return EvalSample(
        id="q1", qus="What is X?", ans="X.", context=context, qus_type="single_hop_specific_query_synthesizer",
        doc_ids=doc_ids, doc_paths=[], llm="anthropic", llm_model="model"
    )


def make_chunk(chunk_id, chunk_texts):
    """
    Input: chunk_id; chunk_texts.
    Output: a Chunk with that id and text.
    What it does: builds the Chunk with placeholder fields.
    """
    return Chunk(chunk_id=chunk_id, chunk_texts=chunk_texts, chunk_size=2, chunk_type="fixed", source="file.pdf", page_numbers=[0])


def make_retrieved(chunks, reranking=False, top_k=4, rerank_top_k=0):
    """
    Input: chunks, the found chunks best first; reranking; top_k; rerank_top_k.
    Output: a Retrieved of question q1.
    What it does: builds the Retrieved the tests score.
    """
    return Retrieved(question_id="q1", reranking=reranking, top_k=top_k, rerank_top_k=rerank_top_k, chunks=chunks)


def test_evaluate_scores_a_relevant_chunk_at_rank_two():
    eval_sample = make_eval_sample(["d1"], ["the cat sat on the mat"])
    retrieved = make_retrieved([make_chunk("d2_0", "the cat sat on the mat"), make_chunk("d1_0", "the cat sat on the mat")])
    retrieved_eval = RetrievalEvaluation().evaluate(retrieved, eval_sample)
    assert retrieved_eval.hit == 1
    assert retrieved_eval.first_relevant_rank == 2
    assert retrieved_eval.mrr == 0.5
    assert retrieved_eval.precision == 1 / 4
    assert retrieved_eval.recall == 1.0
    assert retrieved_eval.ndcg == 1.0 / math.log2(3)


def test_a_miss_scores_zero():
    eval_sample = make_eval_sample(["d1"], ["the cat sat on the mat"])
    retrieved = make_retrieved([make_chunk("d1_0", "completely different words here")])
    retrieved_eval = RetrievalEvaluation().evaluate(retrieved, eval_sample)
    assert (retrieved_eval.hit, retrieved_eval.mrr, retrieved_eval.ndcg, retrieved_eval.recall, retrieved_eval.first_relevant_rank) == (0, 0.0, 0.0, 0.0, 0)


def test_a_chunk_needs_the_eval_sample_doc_and_a_passage_overlap():
    eval_sample = make_eval_sample(["d1"], ["the cat sat"])
    retrieved = make_retrieved([make_chunk("d2_0", "the cat sat"), make_chunk("d1_0", "dog ran far away"), make_chunk("d1_1", "the cat sat")])
    retrieved_eval = RetrievalEvaluation().evaluate(retrieved, eval_sample)
    assert retrieved_eval.first_relevant_rank == 3
    assert retrieved_eval.precision == 1 / 4


def test_recall_counts_each_passage_found():
    eval_sample = make_eval_sample(["d1"], ["the cat sat", "a dog ran"])
    retrieved = make_retrieved([make_chunk("d1_0", "the cat sat")])
    assert RetrievalEvaluation().evaluate(retrieved, eval_sample).recall == 0.5


def test_a_reranked_result_is_scored_at_rerank_top_k():
    eval_sample = make_eval_sample(["d1"], ["the cat sat"])
    retrieved = make_retrieved([make_chunk("d1_0", "the cat sat"), make_chunk("d1_1", "the cat sat")], reranking=True, top_k=4, rerank_top_k=2)
    assert RetrievalEvaluation().evaluate(retrieved, eval_sample).precision == 1.0
