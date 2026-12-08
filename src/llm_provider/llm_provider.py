import litellm

from langchain_litellm import ChatLiteLLM
from langchain_core.callbacks import BaseCallbackHandler

from common.args import OllamaArgs
from llm_provider.validate import validate_llm
from schema.llm import LLMArgs
from schema.llm import LLMCost
from schema.llm import LLMResponse


class TokenCounter(BaseCallbackHandler):
	# Run on_llm_end in the calling thread, so the totals are never updated from two threads at once
	run_inline = True

	def __init__(self):
		"""
		Input: none.
		Output: nothing.
		What it does: starts every count at 0.
		"""
		super().__init__()
		self.number_of_calls = 0
		self.input_tokens = 0
		self.cache_creation_tokens = 0
		self.cache_read_tokens = 0
		self.output_tokens = 0
		# The tokens of each call, since a model's price can depend on the size of one request
		self.calls = []

	def on_llm_end(self, response, **kwargs) -> None:
		"""
		Input: response, the LangChain result of one finished chat model call.
		Output: nothing.
		What it does: adds that call's input, cached and output tokens to the totals. A reply read from the LLM cache is
		not counted, since no call was made and no tokens were spent. LangChain gives such a reply with llm_output None.
		"""
		# A reply from the LLM cache: LangChain sets llm_output only on a real call
		if response.llm_output is None:
			return

		self.number_of_calls = self.number_of_calls + 1
		call = {"input_tokens": 0, "output_tokens": 0, "cache_creation_tokens": 0, "cache_read_tokens": 0}
		for generation_list in response.generations:
			for generation in generation_list:
				message = getattr(generation, "message", None)
				if message is None:
					continue
				usage_metadata = getattr(message, "usage_metadata", None)
				if usage_metadata is None:
					continue
				# input_tokens already includes the cached tokens
				call["input_tokens"] = call["input_tokens"] + usage_metadata["input_tokens"]
				call["output_tokens"] = call["output_tokens"] + usage_metadata["output_tokens"]

				# The cached part, when the provider reports it
				input_token_details = usage_metadata.get("input_token_details")
				if input_token_details is None:
					continue
				cache_creation_tokens = input_token_details.get("cache_creation")
				if cache_creation_tokens is not None:
					call["cache_creation_tokens"] = call["cache_creation_tokens"] + cache_creation_tokens
				cache_read_tokens = input_token_details.get("cache_read")
				if cache_read_tokens is not None:
					call["cache_read_tokens"] = call["cache_read_tokens"] + cache_read_tokens

		self.calls.append(call)
		self.input_tokens = self.input_tokens + call["input_tokens"]
		self.output_tokens = self.output_tokens + call["output_tokens"]
		self.cache_creation_tokens = self.cache_creation_tokens + call["cache_creation_tokens"]
		self.cache_read_tokens = self.cache_read_tokens + call["cache_read_tokens"]


class LLMProvider:
	def __init__(self, llm_args: LLMArgs, ollama_args: OllamaArgs):
		"""
		Input: llm_args; ollama_args.
		Output: nothing.
		What it does: validates the settings and builds the chat model with a token counter.
		"""
		validate_llm(llm_args, ollama_args)

		self.llm_args = llm_args
		self.token_counter = TokenCounter()

		# RAGAS wraps this chat model in LangchainLLMWrapper. generate() uses it too, so every call is counted the same way
		provider = llm_args.llm_model.split("/", 1)[0]
		if provider == "ollama" or provider == "ollama_chat":
			self.chat_model = ChatLiteLLM(
				model=llm_args.llm_model,
				max_tokens=llm_args.max_tokens,
				request_timeout=llm_args.timeout_seconds,
				api_base=ollama_args.ollama_api_base,
				model_kwargs={"num_ctx": ollama_args.ollama_context_length},
				callbacks=[self.token_counter]
			)
		else:
			self.chat_model = ChatLiteLLM(
				model=llm_args.llm_model,
				max_tokens=llm_args.max_tokens,
				request_timeout=llm_args.timeout_seconds,
				callbacks=[self.token_counter]
			)

	def generate(self, system_prompt: str, user_prompt: str, use_cache: bool = True) -> LLMResponse:
		"""
		Input: system_prompt; user_prompt; use_cache, False to neither read nor save a cached reply.
		Output: an LLMResponse.
		What it does: asks the model once. Tokens are 0 for a cached reply.
		"""
		messages = []
		if system_prompt != "":
			messages.append(("system", system_prompt))
		messages.append(("user", user_prompt))

		number_of_calls_before = self.token_counter.number_of_calls
		chat_model = self.chat_model
		if not use_cache:
			chat_model = self.chat_model.model_copy(update={"cache": False})
		response = chat_model.invoke(messages)

		# A reply from the LLM cache spent no tokens: the token counter did not count a call for it
		input_tokens = 0
		output_tokens = 0
		made_a_call = self.token_counter.number_of_calls > number_of_calls_before
		if made_a_call and response.usage_metadata is not None:
			input_tokens = response.usage_metadata["input_tokens"]
			output_tokens = response.usage_metadata["output_tokens"]

		return LLMResponse(
			llm_model=self.llm_args.llm_model,
			text=response.text,
			input_tokens=input_tokens,
			output_tokens=output_tokens
		)

	def generate_batch(self, prompts: list[tuple[str, str]]) -> list[LLMResponse]:
		"""
		Input: prompts, a list of (system_prompt, user_prompt).
		Output: one LLMResponse per prompt.
		What it does: sends all the prompts in one batch.
		"""
		messages_list = []
		for system_prompt, user_prompt in prompts:
			messages = []
			if system_prompt != "":
				messages.append(("system", system_prompt))
			messages.append(("user", user_prompt))
			messages_list.append(messages)

		number_of_calls_before = self.token_counter.number_of_calls
		responses = self.chat_model.batch(messages_list)
		made_a_call = self.token_counter.number_of_calls > number_of_calls_before

		llm_responses = []
		for response in responses:
			input_tokens = 0
			output_tokens = 0
			if made_a_call and response.usage_metadata is not None:
				input_tokens = response.usage_metadata["input_tokens"]
				output_tokens = response.usage_metadata["output_tokens"]
			llm_responses.append(LLMResponse(
				llm_model=self.llm_args.llm_model,
				text=response.text,
				input_tokens=input_tokens,
				output_tokens=output_tokens
			))
		return llm_responses

	def compute_cost(self) -> LLMCost:
		"""
		Input: none.
		Output: an LLMCost with the calls, tokens and cost of every call made so far, in US dollars.
		What it does: prices each call with LiteLLM's price map, prints the totals and returns them.
		A local Ollama model costs 0.
		"""
		llm_model = self.llm_args.llm_model
		token_counter = self.token_counter

		# Each call is priced on its own. prompt_tokens is every input token, and LiteLLM prices its cached part at the
		# cache prices
		total_cost = 0.0
		for call in token_counter.calls:
			input_cost, output_cost = litellm.cost_per_token(
				model=llm_model,
				prompt_tokens=call["input_tokens"],
				completion_tokens=call["output_tokens"],
				cache_creation_input_tokens=call["cache_creation_tokens"],
				cache_read_input_tokens=call["cache_read_tokens"]
			)
			total_cost = total_cost + input_cost + output_cost

		print(f"{llm_model} calls : {token_counter.number_of_calls}")
		print(
			f"{llm_model} input tokens : {token_counter.input_tokens} "
			f"(cache written : {token_counter.cache_creation_tokens}, cache read : {token_counter.cache_read_tokens})"
		)
		print(f"{llm_model} output tokens : {token_counter.output_tokens}")
		print(f"{llm_model} cost : ${total_cost:.4f}")

		return LLMCost(
			llm_model=llm_model,
			number_of_calls=token_counter.number_of_calls,
			input_tokens=token_counter.input_tokens,
			cache_creation_tokens=token_counter.cache_creation_tokens,
			cache_read_tokens=token_counter.cache_read_tokens,
			output_tokens=token_counter.output_tokens,
			total_cost=total_cost
		)
