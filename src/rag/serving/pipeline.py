import json
import os
import re
import time

import yaml

from common import constants
from common.error_messages import ANSWER_EVAL_FAILED_DEV_MESSAGE
from common.error_messages import PIPELINE_SUCCESS_DEV_MESSAGE
from common.error_messages import PipelineError
from common.args import EmbedderArgs
from common.args import FaissArgs
from common.args import QueryArgs
from common.args import QueryLLMArgs
from common.args import RetrievalArgs
from common.args import OllamaArgs
from common.args import VectorDbArgs
from evaluation.answer_evaluation import AnswerEvaluation
from rag.build.chunking.cache import load_chunks
from rag.build.embedding.embedding import make_embedding_model
from rag.build.indexing.bm25_indexing import load_bm25_index_from_path
from rag.build.indexing.faiss_indexing import load_faiss_index_from_path
from rag.build.indexing.vectordb.qdrant import load_vectordb_from_path
from rag.serving.answer import AnswerGenerator
from rag.serving.context import ContextBuilder
from rag.serving.prompt import PromptBuilder
from rag.serving.query.query import QueryTransformation
from rag.serving.retrieval.retrieval import Retrieval
from rag.serving.retrieval.single_retrieval import fuse_retrieved_chunks
from schema.answer import Answer
from schema.answer_eval import AnswerEval
from schema.citation import Citation
from schema.llm import LLMArgs
from schema.llm import LLMCost
from schema.response import Latency
from schema.response import Model
from schema.response import Response
from schema.response import Status
from schema.retrieved import Retrieved


# The two states of a Status
STATE_SUCCESSFUL = "successful"
STATE_FAILED = "failed"

# The answer text of a question that failed
DEFAULT_ANSWER = "I do not know"


class PipelineStartupError(Exception):
	def __init__(self, pipeline_error: PipelineError, error: Exception):
		"""
		Input: pipeline_error, the startup error; error, the raised error.
		Output: nothing.
		What it does: keeps the client and developer messages of a startup error.
		"""
		self.pipeline_error = pipeline_error
		self.message = pipeline_error.message
		self.dev_msg = f"{pipeline_error.dev_msg} {type(error).__name__} : {error}"
		super().__init__(self.dev_msg)


class Pipeline:
	def __init__(self, pipeline_config_path: str, best_setup_path: str):
		"""
		Input: pipeline_config_path; best_setup_path.
		Output: nothing.
		What it does: loads the indexes and builds every layer once. Raises PipelineStartupError on failure.
		"""
		# The part being built, so an error can be named by it
		startup_error = PipelineError.STARTUP_UNEXPECTED
		try:
			# 1. The pipeline config
			startup_error = PipelineError.STARTUP_CONFIG
			with open(pipeline_config_path, encoding="utf-8") as f:
				pipeline_config = yaml.safe_load(f)
			query_output_path = pipeline_config["inputs"]["query_output_path"]
			answer_output_path = pipeline_config["inputs"]["answer_output_path"]
			self.use_cache = pipeline_config["cache"]["use_cache"]
			answer_llm_args = LLMArgs(
				llm_model=pipeline_config["answer_llm"]["model"],
				max_tokens=pipeline_config["answer_llm"]["max_tokens"],
				timeout_seconds=pipeline_config["answer_llm"]["timeout_seconds"]
			)
			answer_eval_output_path = pipeline_config["inputs"]["answer_eval_output_path"]
			answer_eval_llm_args = LLMArgs(
				llm_model=pipeline_config["answer_eval_llm"]["model"],
				max_tokens=pipeline_config["answer_eval_llm"]["max_tokens"],
				timeout_seconds=pipeline_config["answer_eval_llm"]["timeout_seconds"]
			)
			ollama_args = OllamaArgs(
				ollama_api_base=pipeline_config["ollama"]["api_base"],
				ollama_context_length=pipeline_config["ollama"]["context_length"]
			)

			# 2. The best setup file. The args objects are rebuilt from its JSON
			startup_error = PipelineError.STARTUP_BEST_SETUP
			with open(best_setup_path, encoding="utf-8") as f:
				best_setup_dict = json.load(f)
			setup_dict = best_setup_dict["setup"]
			self.dataset_name = best_setup_dict["dataset_name"]

			embedder_args = EmbedderArgs(**setup_dict["embedder_args"])

			faiss_args = None
			if setup_dict["faiss_args"] is not None:
				faiss_args = FaissArgs(**setup_dict["faiss_args"])

			vectordb_args = None
			if setup_dict["vectordb_args"] is not None:
				vectordb_args = VectorDbArgs(**setup_dict["vectordb_args"])

			query_dict = setup_dict["query_args"]
			query_llm_args = QueryLLMArgs(**query_dict["query_llm_args"])
			query_args = QueryArgs(
				query_llm_args=query_llm_args,
				query_type=query_dict["query_type"],
				n_multi_qus=query_dict["n_multi_qus"]
			)

			retrieval_args = RetrievalArgs(**setup_dict["retrieval_args"])
			retrieved_output_path = setup_dict["retrieved_output_path"]

			# 3. The chunks, the embedding model and the BM25 index
			startup_error = PipelineError.STARTUP_CHUNKS
			self.build_hash = setup_dict["build_hash"]
			self.chunks = load_chunks(setup_dict["chunk_path"], setup_dict["chunk_hash"])
			if self.chunks is None:
				raise FileNotFoundError(f"No saved chunks in {setup_dict['chunk_path']}. Run scripts/build.sh first.")
			startup_error = PipelineError.STARTUP_EMBEDDING_MODEL
			self.embedding_model = make_embedding_model(embedder_args)
			startup_error = PipelineError.STARTUP_BM25_INDEX
			self.bm25_index = load_bm25_index_from_path(setup_dict["bm25_index_path"])

			# 4. The dense index of the setup
			startup_error = PipelineError.STARTUP_DENSE_INDEX
			self.dense_index_type = setup_dict["dense_index_type"]
			if self.dense_index_type == "FAISS":
				self.dense_index = load_faiss_index_from_path(
					faiss_args.faiss_type,
					faiss_args.index_path,
					self.embedding_model,
					faiss_args.nprobe
				)
			elif self.dense_index_type == "VECTORDB":
				self.dense_index = load_vectordb_from_path(
					vectordb_args.collection_name,
					self.embedding_model,
					vectordb_args.qdrant_url
				)
			else:
				startup_error = PipelineError.STARTUP_DENSE_INDEX_TYPE
				raise ValueError(f"dense_index_type ({self.dense_index_type}) must be FAISS or VECTORDB.")

			# 5. The query layer
			startup_error = PipelineError.STARTUP_QUERY_RETRIEVAL
			self.query_transformation = QueryTransformation(query_args, query_output_path)

			# 6. The retrieval layer
			self.retrieval = Retrieval(retrieval_args, retrieved_output_path)

			# 7. The context, prompt and answer layers
			startup_error = PipelineError.STARTUP_UNEXPECTED
			self.context_builder = ContextBuilder()
			self.prompt_builder = PromptBuilder()
			startup_error = PipelineError.STARTUP_LLM
			self.answer_generator = AnswerGenerator(answer_llm_args, ollama_args, answer_output_path)
			self.answer_evaluation = AnswerEvaluation(answer_eval_llm_args, ollama_args, answer_eval_output_path)
		except Exception as error:
			raise PipelineStartupError(startup_error, error) from error

	def invoke(self, qus_id: str, qus: str, run_answer_eval: bool = False, use_cache: bool | None = None) -> Response:
		"""
		Input: qus_id, the question's id; qus, its text; run_answer_eval, True to judge the answer; use_cache, None to use the config value.
		Output: a Response.
		What it does: answers one question with citations, status, latency and LLM costs. It never raises.
		"""
		if use_cache is None:
			use_cache = self.use_cache

		total_start_time = time.perf_counter()
		latency = Latency(
			total_seconds=0.0,
			query_seconds=0.0,
			retrieval_seconds=0.0,
			context_seconds=0.0,
			prompt_seconds=0.0,
			answer_seconds=0.0
		)
		query_model = Model(llm_model="", input_tokens=0, output_tokens=0, cost_usd=0.0, cache_hit=False)
		answer_model = Model(llm_model="", input_tokens=0, output_tokens=0, cost_usd=0.0, cache_hit=False)
		# The step being run, so an error can be named by it
		current_error = PipelineError.UNEXPECTED_FAILED

		try:
			if qus_id.strip() == "" or qus.strip() == "":
				latency.total_seconds = time.perf_counter() - total_start_time
				return self.make_failed_response(
					qus_id, qus, PipelineError.QUERY_EMPTY, PipelineError.QUERY_EMPTY.dev_msg, latency, query_model, answer_model
				)

			# 1. Queries
			current_error = PipelineError.QUERY_FAILED
			step_start_time = time.perf_counter()
			try:
				# The original query type has no query LLM
				query_llm_provider = self.query_transformation.query_llm_provider
				if query_llm_provider is not None:
					query_cost_before = query_llm_provider.compute_cost()
				queries, query_hashes, query_paths = self.query_transformation.query(qus_id, qus, use_cache)
				if query_llm_provider is not None:
					query_model = self.make_step_model(query_cost_before, query_llm_provider.compute_cost())
			finally:
				latency.query_seconds = time.perf_counter() - step_start_time

			# 2. Retrieve each query, one at a time, then fuse their results into one list, best first
			current_error = PipelineError.RETRIEVAL_FAILED
			step_start_time = time.perf_counter()
			try:
				retrieved_results = []
				for query_index in range(len(queries)):
					query = queries[query_index]

					if query.query_type == constants.HYDE_QUERY and query.transformed_query == constants.I_DONT_KNOW:
						continue

					retrieve_result = self.retrieval.retrieve(
						query,
						query_hashes[query_index],
						self.build_hash,
						self.chunks,
						self.embedding_model,
						self.bm25_index,
						self.dense_index,
						self.dense_index_type,
						use_cache
					)
					retrieved_results.append(retrieve_result[0])

				fused_chunks = fuse_retrieved_chunks(retrieved_results)
			finally:
				latency.retrieval_seconds = time.perf_counter() - step_start_time

			if len(fused_chunks) == 0:
				latency.total_seconds = time.perf_counter() - total_start_time
				return self.make_failed_response(
					qus_id, qus, PipelineError.NOTHING_RETRIEVED, PipelineError.NOTHING_RETRIEVED.dev_msg, latency, query_model,
					answer_model
				)

			first_retrieved = retrieved_results[0]
			serving_top_k = first_retrieved.top_k
			if first_retrieved.reranking:
				serving_top_k = first_retrieved.rerank_top_k
			retrieved = Retrieved(
				question_id=first_retrieved.question_id,
				reranking=first_retrieved.reranking,
				top_k=first_retrieved.top_k,
				rerank_top_k=first_retrieved.rerank_top_k,
				chunks=fused_chunks[:serving_top_k]
			)

			# 3. Context
			current_error = PipelineError.CONTEXT_FAILED
			step_start_time = time.perf_counter()
			try:
				context = self.context_builder.context(retrieved)
				retrieved_context_texts = []
				for chunk in retrieved.chunks:
					retrieved_context_texts.append(chunk.chunk_texts)
			finally:
				latency.context_seconds = time.perf_counter() - step_start_time

			# 4. Prompt
			current_error = PipelineError.PROMPT_FAILED
			step_start_time = time.perf_counter()
			try:
				prompt = self.prompt_builder.prompt(context, qus)
			finally:
				latency.prompt_seconds = time.perf_counter() - step_start_time

			# 5. Answer generation
			current_error = PipelineError.ANSWER_FAILED
			step_start_time = time.perf_counter()
			try:
				answer_cost_before = self.answer_generator.answer_llm_provider.compute_cost()
				answer = self.answer_generator.answer(prompt, use_cache)
				answer_model = self.make_step_model(answer_cost_before, self.answer_generator.answer_llm_provider.compute_cost())
			finally:
				latency.answer_seconds = time.perf_counter() - step_start_time
			generated_ans = answer.answer_texts

			# 6. Citations: each [n] marker once, in the order it first appears, from the chunk of block n
			current_error = PipelineError.UNEXPECTED_FAILED
			cited_numbers = []
			for marker in re.findall(r"\[(\d+)\]", generated_ans):
				number = int(marker)
				if number not in cited_numbers:
					cited_numbers.append(number)

			citations = []
			for number in cited_numbers:
				if number < 1 or number > len(context.chunk_ids):
					continue
				chunk_id = context.chunk_ids[number - 1]
				chunk = self.chunks[chunk_id]
				page_numbers = []
				for page_number in chunk.page_numbers:
					page_numbers.append(page_number + 1)
				citations.append(Citation(
					number=number,
					chunk_id=chunk_id,
					source=os.path.basename(chunk.source),
					page_numbers=page_numbers
				))

			latency.total_seconds = time.perf_counter() - total_start_time

			# 7. Answer eval, outside the total latency. A failure leaves the answer successful
			answer_eval = AnswerEval(question_id=qus_id, scores={})
			answer_eval_model = Model(llm_model="", input_tokens=0, output_tokens=0, cost_usd=0.0, cache_hit=False)
			answer_eval_latency = 0.0
			dev_msg = PIPELINE_SUCCESS_DEV_MESSAGE
			if run_answer_eval:
				step_start_time = time.perf_counter()
				try:
					judge_llm_provider = self.answer_evaluation.answer_eval_llm_provider
					judge_cost_before = judge_llm_provider.compute_cost()
					answer_eval = self.answer_evaluation.evaluate_live(qus_id, qus, generated_ans, retrieved_context_texts)
					answer_eval_model = self.make_step_model(judge_cost_before, judge_llm_provider.compute_cost())
				except Exception as error:
					print(f"Answer eval error : {type(error).__name__} : {error}")
					dev_msg = f"{PIPELINE_SUCCESS_DEV_MESSAGE} {ANSWER_EVAL_FAILED_DEV_MESSAGE} {type(error).__name__} : {error}"
				finally:
					answer_eval_latency = time.perf_counter() - step_start_time

			return Response(
				latency=latency,
				question=qus,
				query_model=query_model,
				answer=answer,
				answer_model=answer_model,
				citations=citations,
				retrieved_context_texts=retrieved_context_texts,
				cost_usd=query_model.cost_usd + answer_model.cost_usd,
				answer_eval_model=answer_eval_model,
				answer_eval=answer_eval,
				answer_eval_latency=answer_eval_latency,
				status=Status(state=STATE_SUCCESSFUL, message="", dev_msg=dev_msg)
			)
		except Exception as error:
			print(f"Pipeline error : {type(error).__name__} : {error}")
			dev_msg = f"{current_error.dev_msg} {type(error).__name__} : {error}"
			latency.total_seconds = time.perf_counter() - total_start_time
			return self.make_failed_response(qus_id, qus, current_error, dev_msg, latency, query_model, answer_model)

	def make_step_model(self, cost_before: LLMCost, cost_after: LLMCost) -> Model:
		"""
		Input: cost_before and cost_after, an LLM's running totals around one step.
		Output: the Model of that step.
		What it does: takes the difference of the tokens and cost. No new call means a cache hit.
		"""
		return Model(
			llm_model=cost_after.llm_model,
			input_tokens=cost_after.input_tokens - cost_before.input_tokens,
			output_tokens=cost_after.output_tokens - cost_before.output_tokens,
			cost_usd=cost_after.total_cost - cost_before.total_cost,
			cache_hit=cost_after.number_of_calls == cost_before.number_of_calls
		)

	def make_failed_response(
		self,
		qus_id: str,
		qus: str,
		pipeline_error: PipelineError,
		dev_msg: str,
		latency: Latency,
		query_model: Model,
		answer_model: Model
	) -> Response:
		"""
		Input: the question id and text, its error, developer message, latency and LLMs.
		Output: a failed Response.
		What it does: builds the Response of a failed question.
		"""
		return Response(
			latency=latency,
			question=qus,
			query_model=query_model,
			answer=Answer(question_id=qus_id, answer_texts=DEFAULT_ANSWER),
			answer_model=answer_model,
			citations=[],
			retrieved_context_texts=[],
			cost_usd=query_model.cost_usd + answer_model.cost_usd,
			answer_eval_model=Model(llm_model="", input_tokens=0, output_tokens=0, cost_usd=0.0, cache_hit=False),
			answer_eval=AnswerEval(question_id=qus_id, scores={}),
			answer_eval_latency=0.0,
			status=Status(state=STATE_FAILED, message=pipeline_error.message, dev_msg=dev_msg)
		)
