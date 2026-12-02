"""
test_answer.py

Tests for the answer layer: AnswerGenerator makes one Answer from one Prompt, and AnswerLLMCache saves the answer LLM's
replies. No LLM is called: LLMProvider is a fake and the cache test uses LiteLLM's mock_response.
"""

import os
import types

import pytest
from langchain_litellm import ChatLiteLLM

from common.args import OllamaArgs
from rag.serving import answer as answer_module
from rag.serving.answer import AnswerGenerator
from rag.serving.answer import AnswerLLMCache
from schema.llm import LLMArgs
from schema.prompt import Prompt


class FakeAnswerLLMProvider:
    """
    Stand-in for LLMProvider. It records how it was built and every prompt it was asked, and answers with a fixed reply.
    """

    built = []
    generate_calls = []
    cost_calls = []

    def __init__(self, llm_args, ollama_args):
        """
        Input: llm_args and ollama_args, as LLMProvider takes them.
        Output: nothing.
        What it does: records them, and gives the fake a chat model with an empty cache field, like the LangChain chat
        model the cache is attached to.
        """
        FakeAnswerLLMProvider.built.append((llm_args, ollama_args))
        self.chat_model = types.SimpleNamespace(cache=None)

    def generate(self, system_prompt, user_prompt):
        """
        Input: system_prompt and user_prompt.
        Output: a placeholder LLMResponse.
        What it does: records both prompts and returns a fixed reply with fixed tokens.
        """
        FakeAnswerLLMProvider.generate_calls.append((system_prompt, user_prompt))
        return types.SimpleNamespace(llm_model="ollama_chat/llama3.1:8b", text="the reply [1]", input_tokens=11, output_tokens=7)

    def compute_cost(self):
        """
        Input: none.
        Output: nothing.
        What it does: records that the cost was asked for.
        """
        FakeAnswerLLMProvider.cost_calls.append("cost")


@pytest.fixture
def fake_answer_llm(monkeypatch):
    """
    Input: pytest's monkeypatch fixture.
    Output: the FakeAnswerLLMProvider class.
    What it does: makes AnswerGenerator use the fake LLM.
    """
    monkeypatch.setattr(answer_module, "LLMProvider", FakeAnswerLLMProvider)
    FakeAnswerLLMProvider.built = []
    FakeAnswerLLMProvider.generate_calls = []
    FakeAnswerLLMProvider.cost_calls = []
    return FakeAnswerLLMProvider


def make_answer_args():
    """
    Input: none.
    Output: (LLMArgs, OllamaArgs) of an Ollama model with small test values.
    What it does: builds the two args by hand.
    """
    llm_args = LLMArgs(llm_model="ollama_chat/llama3.1:8b", max_tokens=100, timeout_seconds=30)
    ollama_args = OllamaArgs(ollama_api_base="http://ollama-test:11434", ollama_context_length=32768)
    return llm_args, ollama_args


def test_constructor_builds_the_llm_once_and_attaches_the_cache(fake_answer_llm, tmp_path):
    """
    Input: Ollama answer LLM args and an answer folder that does not exist yet.
    Output: how the LLM and its cache were built.
    What it does: checks the folder is created, the LLM is built once from the LLMArgs and OllamaArgs it was given,
    and an AnswerLLMCache in the folder, keyed with the settings LangChain leaves out, is attached to it.
    """
    answer_output_path = os.path.join(str(tmp_path), "answers")

    llm_args, ollama_args = make_answer_args()

    answer_generator = AnswerGenerator(llm_args, ollama_args, answer_output_path)

    assert os.path.isdir(answer_output_path)
    assert len(fake_answer_llm.built) == 1
    assert fake_answer_llm.built == [(llm_args, ollama_args)]
    cache = answer_generator.answer_llm_provider.chat_model.cache
    assert isinstance(cache, AnswerLLMCache)
    assert cache.database_path == os.path.join(answer_output_path, ".langchain.db")
    assert cache.settings_key == "|max_tokens=100|num_ctx=32768|api_base=http://ollama-test:11434"


def test_answer_sends_the_prompts_unchanged_and_fills_the_answer(fake_answer_llm, tmp_path):
    """
    Input: one Prompt.
    Output: the Answer and what the LLM was given.
    What it does: checks both prompts reach the LLM unchanged, the cost is asked for once, and the Answer holds the
    question id, the reply text, the model and the tokens of the call.
    """
    llm_args, ollama_args = make_answer_args()
    answer_generator = AnswerGenerator(llm_args, ollama_args, os.path.join(str(tmp_path), "answers"))
    prompt = Prompt(question_id="q1", system_prompt="the system prompt", user_prompt="Context:\ntext\n\nQuestion: What is X?")

    answer = answer_generator.answer(prompt)

    assert fake_answer_llm.generate_calls == [("the system prompt", "Context:\ntext\n\nQuestion: What is X?")]
    assert fake_answer_llm.cost_calls == ["cost"]
    assert answer.question_id == "q1"
    assert answer.answer_texts == "the reply [1]"
    assert answer.llm_model == "ollama_chat/llama3.1:8b"
    assert (answer.input_tokens, answer.output_tokens) == (11, 7)


def test_answer_llm_cache_gives_the_saved_reply_back(tmp_path):
    """
    Input: the same prompt asked twice, through two caches on the same file, with a different mocked reply each time.
    Output: both replies.
    What it does: checks the second ask reads the first reply back as plain text, with LiteLLM's usage saved as a dict.
    """
    database_path = os.path.join(str(tmp_path), ".langchain.db")
    settings_key = "|max_tokens=100|num_ctx=32768|api_base=http://localhost:11434"
    messages = [("user", "Context: text. Question: What is X?")]

    replies = []
    for mock_reply in ["reply one", "reply two"]:
        chat_model = ChatLiteLLM(
            model="ollama_chat/llama3.1:8b",
            max_tokens=100,
            request_timeout=30,
            api_base="http://localhost:11434",
            model_kwargs={"num_ctx": 32768, "mock_response": mock_reply},
        )
        chat_model.cache = AnswerLLMCache(database_path, settings_key)
        replies.append(chat_model.invoke(messages))

    assert replies[0].text == "reply one"
    assert replies[1].text == "reply one"
    assert isinstance(replies[1].response_metadata["token_usage"], dict)
