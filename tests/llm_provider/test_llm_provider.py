"""
test_llm_provider.py

Tests for llm_provider.llm_provider. Calls use LiteLLM's mock_response, so no real API or Ollama server is called.
LiteLLM's mock reply reports 10 input tokens and 20 output tokens.
"""

import litellm
import pytest
from langchain_core.caches import InMemoryCache
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration
from langchain_core.outputs import LLMResult

from llm_provider.llm_provider import LLMProvider
from llm_provider.llm_provider import TokenCounter

PAID_MODEL = "anthropic/claude-sonnet-5-5"
OLLAMA_MODEL = "ollama_chat/llama3.1:8b"


def set_mock_reply(llm_provider, reply_text):
    """
    Input: llm_provider, an LLMProvider; reply_text, the text the model should reply with.
    Output: nothing.
    What it does: makes every call of the provider's chat model return reply_text through LiteLLM's mock_response.
    """
    llm_provider.chat_model.model_kwargs["mock_response"] = reply_text


# ---------- __init__ ----------


def test_init_validates_settings(monkeypatch, make_llm_args, make_ollama_args):
    """
    Input: a paid model with ALLOW_PAID_API not set.
    Output: ValueError.
    What it does: checks a paid model is never built without the opt-in, even if the layer did not validate first.
    """
    monkeypatch.delenv("ALLOW_PAID_API", raising=False)

    with pytest.raises(ValueError, match="ALLOW_PAID_API"):
        LLMProvider(make_llm_args(), make_ollama_args())


def test_init_builds_paid_chat_model_without_ollama_settings(paid_api_allowed, make_llm_args, make_ollama_args):
    """
    Input: a paid model.
    Output: the chat model's settings.
    What it does: checks the model, max_tokens and timeout are passed, and no Ollama URL or context length.
    """
    llm_provider = LLMProvider(make_llm_args(max_tokens=123, timeout_seconds=45), make_ollama_args())

    assert llm_provider.chat_model.model == PAID_MODEL
    assert llm_provider.chat_model.max_tokens == 123
    assert llm_provider.chat_model.request_timeout == 45
    assert llm_provider.chat_model.api_base is None
    assert "num_ctx" not in llm_provider.chat_model.model_kwargs


def test_init_builds_ollama_chat_model_with_ollama_settings(fake_ollama_server, make_llm_args, make_ollama_args):
    """
    Input: an Ollama model.
    Output: the chat model's settings.
    What it does: checks the Ollama URL and context length from ollama_args are passed.
    """
    llm_provider = LLMProvider(make_llm_args(llm_model=OLLAMA_MODEL), make_ollama_args(ollama_context_length=8192))

    assert llm_provider.chat_model.api_base == "http://ollama-test:11434"
    assert llm_provider.chat_model.model_kwargs["num_ctx"] == 8192


# ---------- generate ----------


def test_generate_returns_reply_and_tokens(paid_api_allowed, make_llm_args, make_ollama_args):
    """
    Input: a system prompt and a user prompt, with a mocked reply.
    Output: the LLMResponse.
    What it does: checks the reply text, model and tokens come back.
    """
    llm_provider = LLMProvider(make_llm_args(), make_ollama_args())
    set_mock_reply(llm_provider, "Hello there.")

    llm_response = llm_provider.generate("Be brief.", "Say hello.")

    assert llm_response.text == "Hello there."
    assert llm_response.llm_model == PAID_MODEL
    assert llm_response.input_tokens == 10
    assert llm_response.output_tokens == 20


def test_generate_calls_are_counted(paid_api_allowed, make_llm_args, make_ollama_args):
    """
    Input: two generate calls.
    Output: the token counter.
    What it does: checks every call and its tokens are added up.
    """
    llm_provider = LLMProvider(make_llm_args(), make_ollama_args())
    set_mock_reply(llm_provider, "ok")

    llm_provider.generate("", "first")
    llm_provider.generate("", "second")

    assert llm_provider.token_counter.number_of_calls == 2
    assert llm_provider.token_counter.input_tokens == 20
    assert llm_provider.token_counter.output_tokens == 40


def test_generate_batch_returns_one_reply_per_prompt_and_counts_every_call(paid_api_allowed, make_llm_args, make_ollama_args):
    """
    Input: three (system prompt, user prompt) pairs, one with no system prompt, with a mocked reply.
    Output: the LLMResponse list and the token counter.
    What it does: checks one reply with its model and tokens comes back for each pair, and every call of the batch is
    counted.
    """
    llm_provider = LLMProvider(make_llm_args(), make_ollama_args())
    set_mock_reply(llm_provider, "ok")

    llm_responses = llm_provider.generate_batch([("Be brief.", "first"), ("", "second"), ("Be brief.", "third")])

    assert len(llm_responses) == 3
    for llm_response in llm_responses:
        assert llm_response.text == "ok"
        assert llm_response.llm_model == PAID_MODEL
        assert llm_response.input_tokens == 10
        assert llm_response.output_tokens == 20
    assert llm_provider.token_counter.number_of_calls == 3
    assert llm_provider.token_counter.input_tokens == 30
    assert llm_provider.token_counter.output_tokens == 60


def test_chat_model_calls_are_counted(paid_api_allowed, make_llm_args, make_ollama_args):
    """
    Input: one direct chat_model call, as RAGAS makes them.
    Output: the token counter.
    What it does: checks calls that do not go through generate are counted too.
    """
    llm_provider = LLMProvider(make_llm_args(), make_ollama_args())
    set_mock_reply(llm_provider, "{\"answer\": \"ok\"}")

    llm_provider.chat_model.invoke("Reply in JSON.")

    assert llm_provider.token_counter.number_of_calls == 1
    assert llm_provider.token_counter.input_tokens == 10
    assert llm_provider.token_counter.output_tokens == 20


# ---------- TokenCounter ----------


def test_token_counter_adds_cached_tokens():
    """
    Input: one finished real call (llm_output set) that reports the provider's prompt cache written and read tokens.
    Output: the token counter.
    What it does: checks the cached parts are counted next to all input tokens.
    """
    message = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": 100,
            "output_tokens": 5,
            "total_tokens": 105,
            "input_token_details": {"cache_creation": 30, "cache_read": 50},
        },
    )
    token_counter = TokenCounter()

    token_counter.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]], llm_output={"token_usage": {}}))

    assert token_counter.number_of_calls == 1
    assert token_counter.input_tokens == 100
    assert token_counter.cache_creation_tokens == 30
    assert token_counter.cache_read_tokens == 50
    assert token_counter.output_tokens == 5


def test_token_counter_skips_a_reply_from_the_llm_cache():
    """
    Input: one reply read from the LLM cache, which LangChain gives with llm_output None.
    Output: the token counter.
    What it does: checks no call and no tokens are counted, since no call was made.
    """
    message = AIMessage(content="ok", usage_metadata={"input_tokens": 100, "output_tokens": 5, "total_tokens": 105})
    token_counter = TokenCounter()

    token_counter.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]], llm_output=None))

    assert token_counter.number_of_calls == 0
    assert token_counter.input_tokens == 0
    assert token_counter.output_tokens == 0


def test_cached_reply_is_not_counted(paid_api_allowed, make_llm_args, make_ollama_args):
    """
    Input: the same prompt sent twice through generate, with LangChain's in-memory LLM cache on the chat model.
    Output: both LLMResponses and the token counter.
    What it does: checks the second reply comes from the cache with the same text and 0 tokens, and only the first
    call is counted.
    """
    llm_provider = LLMProvider(make_llm_args(), make_ollama_args())
    llm_provider.chat_model.cache = InMemoryCache()
    set_mock_reply(llm_provider, "ok")

    first_response = llm_provider.generate("", "same prompt")
    second_response = llm_provider.generate("", "same prompt")

    assert first_response.input_tokens == 10
    assert first_response.output_tokens == 20
    assert second_response.text == "ok"
    assert second_response.input_tokens == 0
    assert second_response.output_tokens == 0
    assert llm_provider.token_counter.number_of_calls == 1
    assert llm_provider.token_counter.input_tokens == 10
    assert llm_provider.token_counter.output_tokens == 20


# ---------- compute_cost ----------


# A model whose price depends on the size of one request
TIERED_MODEL = "anthropic/claude-haiku-5-5"


def make_call(input_tokens, output_tokens, cache_read_tokens):
    """
    Input: the tokens of one call.
    Output: one entry of TokenCounter.calls.
    What it does: builds it with no cache writes.
    """
    return {
        "input_tokens": input_tokens, "output_tokens": output_tokens, "cache_creation_tokens": 0,
        "cache_read_tokens": cache_read_tokens,
    }


def count_call(token_counter, input_tokens, output_tokens, llm_output):
    """
    Input: token_counter; the tokens; llm_output, None for a cached reply.
    Output: nothing.
    What it does: hands the counter one finished call.
    """
    message = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": input_tokens + output_tokens,
        },
    )
    token_counter.on_llm_end(LLMResult(generations=[[ChatGeneration(message=message)]], llm_output=llm_output))


@pytest.mark.parametrize("call_sizes, input_price, output_price", [
    ([60000, 60000, 60000], 0.10, 0.50),
    ([150000], 0.50, 2.50),
])
def test_compute_cost_prices_each_call_by_its_own_size(
    paid_api_allowed, make_llm_args, make_ollama_args, call_sizes, input_price, output_price
):
    """
    Input: small calls that add up to more than 100,000 tokens, and one call over 100,000 tokens.
    Output: the LLMCost.
    What it does: checks the small calls get the low price and the large call the high price.
    """
    llm_provider = LLMProvider(make_llm_args(llm_model=TIERED_MODEL), make_ollama_args())
    for call_size in call_sizes:
        count_call(llm_provider.token_counter, call_size, 1000, {"token_usage": {}})

    llm_cost = llm_provider.compute_cost()

    expected_cost = (sum(call_sizes) * input_price + len(call_sizes) * 1000 * output_price) / 1000000
    assert llm_cost.total_cost == pytest.approx(expected_cost)
    assert llm_cost.input_tokens == sum(call_sizes)


def test_compute_cost_adds_nothing_for_a_cached_reply(paid_api_allowed, make_llm_args, make_ollama_args):
    """
    Input: one real call and one cached reply.
    Output: the costs before and after the cached reply.
    What it does: checks the cached reply changes no cost.
    """
    llm_provider = LLMProvider(make_llm_args(llm_model=TIERED_MODEL), make_ollama_args())
    count_call(llm_provider.token_counter, 1000, 100, {"token_usage": {}})
    cost_before = llm_provider.compute_cost().total_cost

    count_call(llm_provider.token_counter, 1000, 100, None)

    assert llm_provider.compute_cost().total_cost == cost_before


def test_compute_cost_uses_litellm_prices(paid_api_allowed, make_llm_args, make_ollama_args):
    """
    Input: one paid call of 10 input and 20 output tokens.
    Output: the LLMCost.
    What it does: checks the cost matches LiteLLM's price map for the model.
    """
    llm_provider = LLMProvider(make_llm_args(), make_ollama_args())
    set_mock_reply(llm_provider, "ok")
    llm_provider.generate("", "hello")

    llm_cost = llm_provider.compute_cost()

    model_prices = litellm.get_model_info(model=PAID_MODEL)
    expected_cost = 10 * model_prices["input_cost_per_token"] + 20 * model_prices["output_cost_per_token"]
    assert llm_cost.total_cost == pytest.approx(expected_cost)
    assert llm_cost.total_cost > 0
    assert llm_cost.number_of_calls == 1
    assert llm_cost.input_tokens == 10
    assert llm_cost.output_tokens == 20


def test_compute_cost_prices_cache_reads_at_cache_price(paid_api_allowed, make_llm_args, make_ollama_args):
    """
    Input: 1000 input tokens, once with none cached and once with all read from the cache.
    Output: the two costs.
    What it does: checks cache reads cost less than normal input tokens.
    """
    llm_provider = LLMProvider(make_llm_args(), make_ollama_args())
    llm_provider.token_counter.calls = [make_call(1000, 0, 0)]
    uncached_cost = llm_provider.compute_cost().total_cost

    llm_provider.token_counter.calls = [make_call(1000, 0, 1000)]
    cached_cost = llm_provider.compute_cost().total_cost

    assert cached_cost < uncached_cost


def test_compute_cost_is_zero_for_ollama(fake_ollama_server, make_llm_args, make_ollama_args):
    """
    Input: one Ollama call.
    Output: the LLMCost.
    What it does: checks a local model costs 0.
    """
    llm_provider = LLMProvider(make_llm_args(llm_model=OLLAMA_MODEL), make_ollama_args())
    set_mock_reply(llm_provider, "ok")
    llm_provider.generate("", "hello")

    llm_cost = llm_provider.compute_cost()

    assert llm_cost.total_cost == 0
    assert llm_cost.number_of_calls == 1
