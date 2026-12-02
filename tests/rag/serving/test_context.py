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
            source="/data/pdfs/report.pdf",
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
    assert context.context_texts == "[1] report.pdf, page 1\ntext1"


def test_context_reorders_the_chunks_with_long_context_reorder():
    """
    Input: a Retrieved with six chunks, best first.
    Output: the Context.
    What it does: checks the best chunks are at the start and the end and the weakest are in the middle, and the
    numbered blocks follow the same order, so [n] is chunk_ids[n - 1].
    """
    context = ContextBuilder().context(make_retrieved([1, 2, 3, 4, 5, 6]))

    assert context.chunk_ids == ["c2", "c4", "c6", "c5", "c3", "c1"]
    assert context.context_texts == (
        "[1] report.pdf, page 1\ntext2\n\n[2] report.pdf, page 1\ntext4\n\n[3] report.pdf, page 1\ntext6\n\n"
        "[4] report.pdf, page 1\ntext5\n\n[5] report.pdf, page 1\ntext3\n\n[6] report.pdf, page 1\ntext1"
    )


def test_context_joins_the_blocks_with_a_blank_line():
    """
    Input: a Retrieved with two chunks.
    Output: the Context.
    What it does: checks one blank line is between the two blocks, in the order LongContextReorder gives for two chunks.
    """
    context = ContextBuilder().context(make_retrieved([1, 2]))

    assert context.context_texts == "[1] report.pdf, page 1\ntext2\n\n[2] report.pdf, page 1\ntext1"


def test_context_labels_a_chunk_across_pages_with_its_first_and_last_page_plus_one():
    """
    Input: a Retrieved with one chunk on the saved pages 2 and 3.
    Output: the Context.
    What it does: checks the block shows the file name without its folder and the pages 3-4.
    """
    retrieved = make_retrieved([1])
    retrieved.chunks[0].page_numbers = [2, 3]

    context = ContextBuilder().context(retrieved)

    assert context.context_texts == "[1] report.pdf, pages 3-4\ntext1"
