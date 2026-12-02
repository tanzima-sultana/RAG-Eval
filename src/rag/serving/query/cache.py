import dataclasses
import json
import os
import sqlite3

from langchain_community.cache import SQLiteCache
from langchain_core.load import loads
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration

from schema.query import Query


def save_query(query_file_path: str, query: Query) -> None:
	"""
	Input: query_file_path; query, one Query.
	Output: nothing.
	What it does: saves the query without its question id, through a temporary file.
	"""
	os.makedirs(os.path.dirname(query_file_path), exist_ok=True)

	query_dict = dataclasses.asdict(query)
	del query_dict["question_id"]

	temporary_file = query_file_path + ".tmp"
	with open(temporary_file, "w", encoding="utf-8") as f:
		json.dump(query_dict, f, indent=2)
	os.replace(temporary_file, query_file_path)


def load_query(query_file_path: str, question_id: str) -> Query | None:
	"""
	Input: query_file_path; question_id, the id of the current question.
	Output: the saved Query with that id, or None if there is no file.
	What it does: reads a saved query.
	"""
	if not os.path.exists(query_file_path):
		return None

	with open(query_file_path, encoding="utf-8") as f:
		query_dict = json.load(f)
	query_dict["question_id"] = question_id
	query = Query(**query_dict)
	return query


class QueryLLMCache(SQLiteCache):
	def __init__(self, database_path: str, settings_key: str):
		"""
		Input: database_path; settings_key.
		Output: nothing.
		What it does: opens the query LLM's SQLite reply cache.
		"""
		super().__init__(database_path=database_path)
		self.database_path = database_path
		self.settings_key = settings_key

	def lookup(self, prompt: str, llm_string: str) -> list[ChatGeneration] | None:
		"""
		Input: prompt; llm_string.
		Output: the saved replies, or None.
		What it does: reads the query LLM's saved replies.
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
		What it does: saves the query LLM's replies in a form LangChain can store.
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
