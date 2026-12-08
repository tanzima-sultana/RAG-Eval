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
		Input: database_path; settings_key.
		Output: nothing.
		What it does: opens the answer LLM's SQLite reply cache.
		"""
		super().__init__(database_path=database_path)
		self.database_path = database_path
		self.settings_key = settings_key

	def lookup(self, prompt: str, llm_string: str) -> list[ChatGeneration] | None:
		"""
		Input: prompt; llm_string.
		Output: the saved replies, or None.
		What it does: reads the answer LLM's saved replies.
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
		Input: prompt; llm_string; return_val.
		Output: nothing.
		What it does: saves the answer LLM's replies in a form LangChain can store.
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
		Input: llm_args; ollama_args; answer_output_path.
		Output: nothing.
		What it does: builds the answer LLM and its reply cache once.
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

	def answer(self, prompt: Prompt, use_cache: bool = True) -> Answer:
		"""
		Input: prompt, the Prompt of one question; use_cache, False to neither read nor save a cached reply.
		Output: the Answer of the question.
		What it does: sends the system prompt and the user prompt to the answer LLM, prints its calls, tokens and running
		cost, and returns its reply. A reply read from the cache is not counted and costs 0.
		"""
		response = self.answer_llm_provider.generate(prompt.system_prompt, prompt.user_prompt, use_cache)
		self.answer_llm_provider.compute_cost()

		answer = Answer(
			question_id=prompt.question_id,
			answer_texts=response.text
		)
		return answer
