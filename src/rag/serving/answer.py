import os
import sqlite3

from langchain_community.cache import SQLiteCache
from langchain_core.load import loads
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration

from common.args import OllamaArgs
from llm_provider.llm_provider import LLMProvider
from schema.answer import Answer
from schema.llm import LLMArgs
from schema.prompt import Prompt


class AnswerLLMCache(SQLiteCache):
	def __init__(self, database_path: str, settings_key: str):
		"""
		Input: database_path, the SQLite file the answer LLM's replies are saved in; settings_key, the answer LLM settings
		LangChain leaves out of its cache key (max_tokens, the Ollama context length and the Ollama URL), as one string.
		Output: nothing.
		What it does: opens the LangChain SQLite LLM cache on the file, creating its table if needed, and stores the
		file path and settings_key. Each reply is saved under (prompt, LangChain's llm string + settings_key).
		"""
		super().__init__(database_path=database_path)
		self.database_path = database_path
		self.settings_key = settings_key

	def lookup(self, prompt: str, llm_string: str) -> list[ChatGeneration] | None:
		"""
		Input: prompt, the prompt LangChain sends to the answer LLM; llm_string, LangChain's string of the LLM settings.
		Output: the saved replies of this prompt and settings, or None if none is saved.
		What it does: reads the saved rows from the SQLite file and turns each back into a ChatGeneration with
		LangChain's loads, naming the allowed classes explicitly, so no warning is raised and future LangChain versions
		still read them.
		"""
		connection = sqlite3.connect(self.database_path)
		try:
			rows = connection.execute(
				"SELECT response FROM full_llm_cache WHERE prompt = ? AND llm = ? ORDER BY idx",
				(prompt, llm_string + self.settings_key)
			).fetchall()
		finally:
			connection.close()

		if len(rows) == 0:
			return None

		generations = []
		for row in rows:
			generations.append(loads(row[0], allowed_objects=[ChatGeneration, AIMessage]))
		return generations

	def update(self, prompt: str, llm_string: str, return_val: list[ChatGeneration]) -> None:
		"""
		Input: prompt, the prompt LangChain sent to the answer LLM; llm_string, LangChain's string of the LLM settings;
		return_val, the answer LLM's replies.
		Output: nothing.
		What it does: turns LiteLLM's Usage object in each reply's token_usage into a plain dict, on a copy of the
		reply, since LangChain cannot save it, and saves the replies under (prompt, llm_string + settings_key).
		"""
		cleaned_generations = []
		for generation in return_val:
			message = generation.message
			response_metadata = dict(message.response_metadata)
			token_usage = response_metadata.get("token_usage")
			if token_usage is not None and hasattr(token_usage, "model_dump"):
				response_metadata["token_usage"] = token_usage.model_dump()
			cleaned_message = message.model_copy(update={"response_metadata": response_metadata})
			cleaned_generations.append(ChatGeneration(message=cleaned_message, generation_info=generation.generation_info))

		super().update(prompt, llm_string + self.settings_key, cleaned_generations)


class AnswerGenerator:
	def __init__(self, llm_args: LLMArgs, ollama_args: OllamaArgs, answer_output_path: str):
		"""
		Input: llm_args, the answer LLM settings; ollama_args, the Ollama settings, used only for an Ollama model;
		answer_output_path, the folder the answer LLM's replies are cached in, used as given.
		Output: nothing.
		What it does: stores them, creates the folder, then builds the answer LLM once, so every question reuses it.
		LLMProvider validates it, so a paid model needs ALLOW_PAID_API=1. The answer LLM gets a LangChain SQLite LLM cache
		in answer_output_path, so each of its replies is made once and read back on later runs. LangChain's key leaves
		out max_tokens, the Ollama context length and the Ollama URL, so they are added to it.
		"""
		self.llm_args = llm_args
		self.ollama_args = ollama_args
		self.answer_output_path = answer_output_path

		# 1. The folder the cache is in
		os.makedirs(answer_output_path, exist_ok=True)

		# 2. The answer LLM
		self.answer_llm_provider = LLMProvider(llm_args, ollama_args)

		# 3. The LLM cache of the answer LLM only
		settings_key = (
			f"|max_tokens={llm_args.max_tokens}"
			f"|num_ctx={ollama_args.ollama_context_length}"
			f"|api_base={ollama_args.ollama_api_base}"
		)
		self.answer_llm_provider.chat_model.cache = AnswerLLMCache(os.path.join(answer_output_path, ".langchain.db"), settings_key)

	def answer(self, prompt: Prompt) -> Answer:
		"""
		Input: prompt, the Prompt of one question.
		Output: the Answer of the question.
		What it does: sends the system prompt and the user prompt to the answer LLM, prints its calls, tokens and running
		cost, and returns its reply with the tokens of this call. A reply read from the cache is not counted and costs 0.
		"""
		response = self.answer_llm_provider.generate(prompt.system_prompt, prompt.user_prompt)
		self.answer_llm_provider.compute_cost()

		answer = Answer(
			question_id=prompt.question_id,
			answer_texts=response.text,
			llm_model=response.llm_model,
			input_tokens=response.input_tokens,
			output_tokens=response.output_tokens
		)
		return answer
