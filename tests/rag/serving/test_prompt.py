"""
test_prompt.py

Tests for the prompt layer: PromptBuilder makes one Prompt from one Context and the question. No model or LLM is used.
"""

from rag.serving.prompt import SYSTEM_PROMPT
from rag.serving.prompt import PromptBuilder
from schema.context import Context


def make_context(context_texts):
    """
    Input: context_texts, the text of the context.
    Output: a Context for the question q1.
    What it does: builds a Context with one chunk id.
    """
    return Context(question_id="q1", chunk_ids=["c1"], context_texts=context_texts)


def test_prompt_uses_the_fixed_system_prompt():
    """
    Input: a Context and a question.
    Output: the Prompt.
    What it does: checks the system prompt is the fixed text, which names the refusal sentence and the citation.
    """
    prompt = PromptBuilder().prompt(make_context("[1] report.pdf, page 1\ntext1"), "What is X?")

    assert prompt.system_prompt == SYSTEM_PROMPT
    assert "I do not know" in prompt.system_prompt
    assert "[1]" in prompt.system_prompt


def test_prompt_puts_the_context_first_and_the_question_last_with_labels():
    """
    Input: a Context and a question.
    Output: the Prompt.
    What it does: checks the user prompt is the Context label and text, a blank line, then the Question label and the
    original question, and the question id comes from the context.
    """
    prompt = PromptBuilder().prompt(make_context("[1] report.pdf, page 1\ntext1"), "What is X?")

    assert prompt.question_id == "q1"
    assert prompt.user_prompt == "Context:\n[1] report.pdf, page 1\ntext1\n\nQuestion: What is X?"


def test_prompt_keeps_braces_in_the_context_and_the_question():
    """
    Input: a context text and a question that hold curly braces.
    Output: the Prompt.
    What it does: checks the braces come through unchanged, since only the template is read for fields.
    """
    prompt = PromptBuilder().prompt(make_context("[1] a.pdf, page 1\nuse {x} here"), "What is {y}?")

    assert prompt.user_prompt == "Context:\n[1] a.pdf, page 1\nuse {x} here\n\nQuestion: What is {y}?"
