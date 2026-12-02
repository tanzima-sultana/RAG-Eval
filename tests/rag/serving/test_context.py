"""
test_context.py

Tests for the context layer: ContextBuilder makes one Context from one Retrieved. No model or LLM is used.
"""

from rag.serving.context import ContextBuilder
from schema.chunk import Chunk
from schema.retrieved import Retrieved


def make_retrieved(chunk_numbers):
    """
    Input: chunk_numbers, the numbers of the chunks, best first.
    Output: a Retrieved holding one chunk per number.
    What it does: builds chunks with the id c{number} and the text text{number}.
    """
    chunks = []
    for chunk_number in chunk_numbers:
        chunks.append(Chunk(
            chunk_id=f"c{chunk_number}",
            chunk_texts=f"text{chunk_number}",
            chunk_size=1,
            chunk_type="fixed",
            source="report.pdf",
            page_numbers=[0],
        ))
    return Retrieved(question_id="q1", reranking=False, top_k=6, rerank_top_k=0, chunks=chunks)


def test_context_gives_the_one_chunk_of_a_one_chunk_retrieved():
    """
    Input: a Retrieved with one chunk.
    Output: the Context.
    What it does: checks the context holds that chunk's id and text and the question id.
    """
    context = ContextBuilder().context(make_retrieved([1]))

    assert context.question_id == "q1"
    assert context.chunk_ids == ["c1"]
    assert context.context_texts == "text1"


def test_context_reorders_the_chunks_with_long_context_reorder():
    """
    Input: a Retrieved with six chunks, best first.
    Output: the Context.
    What it does: checks the best chunks are at the start and the end and the weakest are in the middle, and the texts
    follow the same order.
    """
    context = ContextBuilder().context(make_retrieved([1, 2, 3, 4, 5, 6]))

    assert context.chunk_ids == ["c2", "c4", "c6", "c5", "c3", "c1"]
    assert context.context_texts == "text2\n\ntext4\n\ntext6\n\ntext5\n\ntext3\n\ntext1"


def test_context_joins_the_texts_with_a_blank_line():
    """
    Input: a Retrieved with two chunks.
    Output: the Context.
    What it does: checks one blank line is between the two texts, in the order LongContextReorder gives for two chunks.
    """
    context = ContextBuilder().context(make_retrieved([1, 2]))

    assert context.context_texts == "text2\n\ntext1"
