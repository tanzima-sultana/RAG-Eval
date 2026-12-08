import os

from common import constants
from common import paths
from common.args import OllamaArgs
from common.args import QueryArgs
from common.args import QueryBenchmarkArgs
from llm_provider.llm_provider import LLMProvider
from rag.serving.query.cache import QueryLLMCache
from rag.serving.query.cache import load_query
from rag.serving.query.cache import save_query
from rag.serving.query.single_query import make_hyde_query
from rag.serving.query.single_query import make_multi_queries
from rag.serving.query.single_query import make_original_query
from rag.serving.query.single_query import make_rewritten_query
from schema.llm import LLMArgs
from schema.query import Query


class QueryTransformation:
	def __init__(self, query_args: QueryArgs, query_output_path: str, query_benchmark_args: QueryBenchmarkArgs | None = None):
		"""
		Input: query_args; query_output_path; query_benchmark_args.
		Output: nothing.
		What it does: validates the settings and builds the query LLM and its cache once.
		"""
		self.query_args = query_args
		self.query_output_path = query_output_path
		self.query_benchmark_args = query_benchmark_args

		# 1. Validate the settings before anything is built
		self.validate()

		# 2. The folder the queries are saved in
		os.makedirs(query_output_path, exist_ok=True)

		# 3. The query LLM, only for the query types that need it. LLMProvider validates it, so a paid model needs
		# ALLOW_PAID_API=1
		self.query_llm_provider = None
		if query_args.query_type != constants.ORIGINAL_QUERY:
			llm_args = LLMArgs(
				llm_model=query_args.query_llm_args.llm_model,
				max_tokens=query_args.query_llm_args.max_tokens,
				timeout_seconds=query_args.query_llm_args.timeout_seconds
			)
			ollama_args = OllamaArgs(
				ollama_api_base=query_args.query_llm_args.ollama_api_base,
				ollama_context_length=query_args.query_llm_args.ollama_context_length
			)
			self.query_llm_provider = LLMProvider(llm_args, ollama_args)

			# 4. The LLM cache of the query LLM only, in query_output_path. LangChain's key leaves out max_tokens, the Ollama
			# context length and the Ollama URL, so they are added to it
			settings_key = (
				f"|max_tokens={query_args.query_llm_args.max_tokens}"
				f"|num_ctx={query_args.query_llm_args.ollama_context_length}"
				f"|api_base={query_args.query_llm_args.ollama_api_base}"
			)
			self.query_llm_provider.chat_model.cache = QueryLLMCache(os.path.join(query_output_path, ".langchain.db"), settings_key)

	def validate(self) -> None:
		"""
		Input: none.
		Output: nothing.
		What it does: raises ValueError if a query setting is not valid. The query LLM is validated by LLMProvider.
		"""
		query_args = self.query_args

		if query_args.n_multi_qus < 1:
			raise ValueError(f"n_multi_qus ({query_args.n_multi_qus}) must be at least 1.")

		supported_query_types = [
			constants.ORIGINAL_QUERY,
			constants.REWRITTEN_QUERY,
			constants.MULTI_QUERY,
			constants.HYDE_QUERY
		]
		if query_args.query_type not in supported_query_types:
			raise ValueError(
				f"query_type ({query_args.query_type}) is not supported. Use \"{constants.ORIGINAL_QUERY}\", "
				f"\"{constants.REWRITTEN_QUERY}\", \"{constants.MULTI_QUERY}\" or \"{constants.HYDE_QUERY}\"."
			)

	def query(self, question_id: str, question: str, use_cache: bool = True) -> tuple[list[Query], list[str], list[str]]:
		"""
		Input: question_id; question; use_cache, False to neither read nor save the cache.
		Output: (queries, hashes, paths).
		What it does: makes or loads the queries of the configured query type.
		"""
		# 1. Validate the input
		if question_id.strip() == "":
			raise ValueError("question_id is empty. Give the id of the question.")
		if question.strip() == "":
			raise ValueError(f"question of {question_id} is empty. Give the question text.")

		# 2. The query type is decided once, here
		query_type = self.query_args.query_type
		if query_type == constants.ORIGINAL_QUERY:
			result = self.query_original(question_id, question, use_cache)
		elif query_type == constants.REWRITTEN_QUERY:
			result = self.query_rewritten(question_id, question, use_cache)
		elif query_type == constants.MULTI_QUERY:
			result = self.query_multi(question_id, question, use_cache)
		else:
			result = self.query_hyde(question_id, question, use_cache)

		# 3. The cost is the running total of every call so far
		if self.query_llm_provider is not None:
			self.query_llm_provider.compute_cost()

		return result

	def query_batch(self, question_ids: list[str], questions: list[str]) -> dict:
		"""
		Input: question_ids, the ids of the questions; questions, their texts, in the same order.
		Output: a dict keyed by question id, each value what query() returns for that question.
		What it does: calls query() once for each question. The query LLM is built once in __init__, not per question.
		"""
		if len(question_ids) != len(questions):
			raise ValueError(
				f"question_ids ({len(question_ids)}) and questions ({len(questions)}) must be the same length."
			)

		results = {}
		for index in range(len(question_ids)):
			question_id = question_ids[index]
			results[question_id] = self.query(question_id, questions[index])
		return results

	def query_original(self, question_id: str, question: str, use_cache: bool) -> tuple[list[Query], list[str], list[str]]:
		"""
		Input: question_id; question, its text; use_cache.
		Output: ([Query], [hash], [path]) of the original query, one item in each list.
		What it does: hashes the question and the settings, loads the saved query if there is one, otherwise makes it
		without an LLM and saves it.
		"""
		query_hash = paths.get_query_hash(self.query_args, question)
		query_path = paths.get_query_file_path(self.query_output_path, query_hash)

		query = None
		if use_cache:
			query = load_query(query_path, question_id)
		if query is None:
			query = make_original_query(self.query_args, question_id, question)
			if use_cache:
				save_query(query_path, query)
		return [query], [query_hash], [query_path]

	def query_rewritten(self, question_id: str, question: str, use_cache: bool) -> tuple[list[Query], list[str], list[str]]:
		"""
		Input: question_id; question, its text; use_cache.
		Output: ([Query], [hash], [path]) of the rewritten query, one item in each list.
		What it does: hashes the question and the settings, loads the saved query if there is one, otherwise asks the
		query LLM to rewrite the question and saves the query.
		"""
		query_hash = paths.get_query_hash(self.query_args, question)
		query_path = paths.get_query_file_path(self.query_output_path, query_hash)

		query = None
		if use_cache:
			query = load_query(query_path, question_id)
		if query is None:
			query = make_rewritten_query(self.query_args, question_id, question, self.query_llm_provider, use_cache)
			if use_cache:
				save_query(query_path, query)
		return [query], [query_hash], [query_path]

	def query_hyde(self, question_id: str, question: str, use_cache: bool) -> tuple[list[Query], list[str], list[str]]:
		"""
		Input: question_id; question, its text; use_cache.
		Output: ([Query], [hash], [path]) of the HyDE query, one item in each list.
		What it does: hashes the question and the settings, loads the saved query if there is one, otherwise asks the
		query LLM for a hypothetical answer and saves the query. Prints 1 if the LLM refused, otherwise 0.
		"""
		query_hash = paths.get_query_hash(self.query_args, question)
		query_path = paths.get_query_file_path(self.query_output_path, query_hash)

		query = None
		if use_cache:
			query = load_query(query_path, question_id)
		if query is None:
			query = make_hyde_query(self.query_args, question_id, question, self.query_llm_provider, use_cache)
			if use_cache:
				save_query(query_path, query)

		hyde_dont_know_count = 0
		if query.transformed_query == constants.I_DONT_KNOW:
			hyde_dont_know_count = 1
		print(f"HyDE I don't know : {hyde_dont_know_count}")
		return [query], [query_hash], [query_path]

	def query_multi(self, question_id: str, question: str, use_cache: bool) -> tuple[list[Query], list[str], list[str]]:
		"""
		Input: question_id; question; use_cache, False to neither read nor save the cache.
		Output: (queries, hashes, paths).
		What it does: asks the LLM for the phrasings and saves each as a query.
		"""
		queries = make_multi_queries(self.query_args, question_id, question, self.query_llm_provider, use_cache)

		query_hashes = []
		query_paths = []
		for query in queries:
			query_hash = paths.get_query_hash(self.query_args, query.transformed_query)
			query_path = paths.get_query_file_path(self.query_output_path, query_hash)
			if use_cache:
				save_query(query_path, query)
			query_hashes.append(query_hash)
			query_paths.append(query_path)

		multi_dont_know_count = 0
		if len(queries) == 0:
			multi_dont_know_count = 1
		print(f"Multi-query I don't know : {multi_dont_know_count}")
		return queries, query_hashes, query_paths
