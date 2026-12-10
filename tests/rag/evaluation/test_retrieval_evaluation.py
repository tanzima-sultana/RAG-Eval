"""
test_retrieval_evaluation.py

Tests for evaluation.retrieval_evaluation on small hand-built results, at chunk level and doc level.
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


def make_build_chunks(chunks):
    """
    Input: chunks, a list of Chunk.
    Output: a dict of chunk_id to Chunk.
    What it does: builds the build_chunks the evaluation takes.
    """
    build_chunks = {}
    for chunk in chunks:
        build_chunks[chunk.chunk_id] = chunk
    return build_chunks


def test_chunk_level_scores_a_relevant_chunk_at_rank_two():
    eval_sample = make_eval_sample(["d1"], ["the cat sat on the mat"])
    chunks = [make_chunk("d2_0", "the cat sat on the mat"), make_chunk("d1_0", "the cat sat on the mat")]
    retrieved_eval = RetrievalEvaluation(4).evaluate(make_retrieved(chunks), eval_sample, make_build_chunks(chunks))
    chunk_level = retrieved_eval.chunk_level
    assert chunk_level.hit == 1
    assert chunk_level.first_relevant_rank == 2
    assert chunk_level.mrr == 0.5
    assert chunk_level.precision == 1 / 4
    assert chunk_level.passage_recall == 1.0
    assert chunk_level.ndcg == 1.0 / math.log2(3)


def test_a_chunk_level_miss_scores_zero():
    eval_sample = make_eval_sample(["d1"], ["the cat sat on the mat"])
    chunks = [make_chunk("d1_0", "completely different words here")]
    retrieved_eval = RetrievalEvaluation(4).evaluate(make_retrieved(chunks), eval_sample, make_build_chunks(chunks))
    chunk_level = retrieved_eval.chunk_level
    assert (chunk_level.hit, chunk_level.mrr, chunk_level.ndcg, chunk_level.passage_recall, chunk_level.first_relevant_rank) == (0, 0.0, 0.0, 0.0, 0)


def test_a_chunk_needs_the_eval_sample_doc_and_a_passage_overlap():
    eval_sample = make_eval_sample(["d1"], ["the cat sat"])
    chunks = [make_chunk("d2_0", "the cat sat"), make_chunk("d1_0", "dog ran far away"), make_chunk("d1_1", "the cat sat")]
    retrieved_eval = RetrievalEvaluation(4).evaluate(make_retrieved(chunks), eval_sample, make_build_chunks(chunks))
    assert retrieved_eval.chunk_level.first_relevant_rank == 3
    assert retrieved_eval.chunk_level.precision == 1 / 4


def test_passage_recall_is_the_passages_covered_over_the_passages():
    eval_sample = make_eval_sample(["d1"], ["the cat sat", "dog ran far away"])
    chunks = [make_chunk("d1_0", "the cat sat")]
    retrieved_eval = RetrievalEvaluation(4).evaluate(make_retrieved(chunks), eval_sample, make_build_chunks(chunks))
    assert retrieved_eval.chunk_level.passage_recall == 0.5


def test_chunks_cover_a_passage_together():
    eval_sample = make_eval_sample(["d1"], ["one two three four five six seven"])
    chunks = [make_chunk("d1_0", "one two three"), make_chunk("d1_1", "five six seven")]
    retrieved_eval = RetrievalEvaluation(4).evaluate(make_retrieved(chunks), eval_sample, make_build_chunks(chunks))
    assert retrieved_eval.chunk_level.passage_recall == 1.0
    assert retrieved_eval.chunk_level.hit == 0


def test_a_chunk_inside_a_long_passage_needs_enough_word_pairs():
    words = []
    for number in range(100):
        words.append(f"word{number}")
    eval_sample = make_eval_sample(["d1"], [" ".join(words)])
    chunks = [make_chunk("d1_0", " ".join(words[:10])), make_chunk("d1_1", " ".join(words[:30]))]
    retrieved_eval = RetrievalEvaluation(4).evaluate(make_retrieved(chunks), eval_sample, make_build_chunks(chunks))
    assert retrieved_eval.chunk_level.first_relevant_rank == 2


def test_numbers_punctuation_and_articles_do_not_stop_a_match():
    eval_sample = make_eval_sample(["d1"], ["Revenue was $1,577."])
    chunks = [make_chunk("d1_0", "the revenue was 1577")]
    retrieved_eval = RetrievalEvaluation(4).evaluate(make_retrieved(chunks), eval_sample, make_build_chunks(chunks))
    assert retrieved_eval.chunk_level.hit == 1


def test_a_one_word_passage_is_matched_on_its_word():
    eval_sample = make_eval_sample(["d1"], ["revenue"])
    chunks = [make_chunk("d1_0", "total revenue rose")]
    retrieved_eval = RetrievalEvaluation(4).evaluate(make_retrieved(chunks), eval_sample, make_build_chunks(chunks))
    assert retrieved_eval.chunk_level.passage_recall == 1.0


def test_ndcg_counts_the_relevant_chunks_that_were_missed():
    eval_sample = make_eval_sample(["d1"], ["the cat sat"])
    build_chunks = make_build_chunks([make_chunk("d1_0", "the cat sat"), make_chunk("d1_1", "the cat sat")])
    retrieved = make_retrieved([make_chunk("d1_0", "the cat sat")])
    retrieved_eval = RetrievalEvaluation(4).evaluate(retrieved, eval_sample, build_chunks)
    expected = 1.0 / (1.0 + 1.0 / math.log2(3))
    assert retrieved_eval.chunk_level.ndcg == expected
    assert retrieved_eval.doc_level.ndcg == expected


def test_a_reranked_result_is_scored_at_rerank_top_k():
    eval_sample = make_eval_sample(["d1"], ["the cat sat"])
    chunks = [make_chunk("d1_0", "the cat sat"), make_chunk("d1_1", "the cat sat")]
    retrieved = make_retrieved(chunks, reranking=True, top_k=4, rerank_top_k=2)
    retrieved_eval = RetrievalEvaluation(2).evaluate(retrieved, eval_sample, make_build_chunks(chunks))
    assert retrieved_eval.chunk_level.precision == 1.0
    assert retrieved_eval.doc_level.precision == 1.0


def test_doc_level_needs_only_the_eval_sample_doc():
    eval_sample = make_eval_sample(["d1"], ["the cat sat"])
    chunks = [make_chunk("d2_0", "the cat sat"), make_chunk("d1_0", "dog ran far away")]
    retrieved_eval = RetrievalEvaluation(4).evaluate(make_retrieved(chunks), eval_sample, make_build_chunks(chunks))
    doc_level = retrieved_eval.doc_level
    assert doc_level.hit == 1
    assert doc_level.first_relevant_rank == 2
    assert doc_level.mrr == 0.5
    assert doc_level.precision == 1 / 4
    assert doc_level.recall == 1.0
    assert doc_level.ndcg == 1.0 / math.log2(3)
    assert retrieved_eval.chunk_level.hit == 0


def test_doc_recall_is_the_expected_documents_found_over_the_expected_documents():
    eval_sample = make_eval_sample(["d1", "d2"], ["the cat sat"])
    chunks = [make_chunk("d1_0", "the cat sat"), make_chunk("d1_1", "the cat sat"), make_chunk("d3_0", "the cat sat")]
    retrieved_eval = RetrievalEvaluation(4).evaluate(make_retrieved(chunks), eval_sample, make_build_chunks(chunks))
    assert retrieved_eval.doc_level.recall == 0.5


def test_a_question_without_documents_scores_zero_at_both_levels():
    eval_sample = make_eval_sample([], [])
    chunks = [make_chunk("d1_0", "the cat sat")]
    retrieved_eval = RetrievalEvaluation(4).evaluate(make_retrieved(chunks), eval_sample, make_build_chunks(chunks))
    assert (retrieved_eval.chunk_level.hit, retrieved_eval.chunk_level.passage_recall) == (0, 0.0)
    assert (retrieved_eval.doc_level.hit, retrieved_eval.doc_level.recall) == (0, 0.0)
