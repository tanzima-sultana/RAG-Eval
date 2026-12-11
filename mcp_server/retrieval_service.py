import logging
import threading
import time

from common import paths
from rag.serving.query.single_query import make_original_query
from rag.serving.retrieval.retrieval import Retrieval

from mcp_server.schema import RetrievedChunk
from mcp_server.schema import RetrieveResponse
from mcp_server.schema import SetupInfo
from mcp_server.schema import Status
from mcp_server.setup_loader import LoadedSetup


logger = logging.getLogger("mcp_server")


class RetrievalService:
	def __init__(self, loaded_setup: LoadedSetup, use_cache: bool, max_question_length: int):
		"""
		Input: loaded_setup; use_cache; max_question_length, the longest question accepted in characters.
		Output: nothing.
		What it does: builds the retrieval layer, the setup information and the lock once.
		"""
		self.loaded_setup = loaded_setup
		self.use_cache = use_cache
		self.max_question_length = max_question_length
		self.retrieval = Retrieval(loaded_setup.retrieval_args, loaded_setup.retrieved_output_path)
		# Only one retrieval runs at a time, so calls do not share the embedding model and reranker at once
		self.retrieval_lock = threading.Lock()

		faiss_type = None
		nprobe = None
		if loaded_setup.faiss_args is not None:
			faiss_type = loaded_setup.faiss_args.faiss_type
			nprobe = loaded_setup.faiss_args.nprobe
		collection_name = None
		if loaded_setup.vectordb_args is not None:
			collection_name = loaded_setup.vectordb_args.collection_name

		self.setup_info = SetupInfo(
			dataset_name=loaded_setup.dataset_name,
			embedding_model=loaded_setup.embedder_args.model_name,
			dense_index_type=loaded_setup.dense_index_type,
			faiss_type=faiss_type,
			nprobe=nprobe,
			collection_name=collection_name,
			reranking=loaded_setup.retrieval_args.reranking,
			top_k=loaded_setup.retrieval_args.top_k,
			rerank_top_k=loaded_setup.retrieval_args.rerank_top_k,
			cross_encoder_model=loaded_setup.retrieval_args.cross_encoder_model
		)

	def retrieve(self, question_id: str, question: str) -> RetrieveResponse:
		"""
		Input: question_id, the caller's id of the question; question.
		Output: a RetrieveResponse holding the given question_id, with status failed for a refused question or a retrieval error.
		What it does: checks the question, makes its original query, retrieves its chunks and logs the call.
		"""
		# 1. Check the question
		if question.strip() == "":
			logger.warning("Refused an empty question")
			return RetrieveResponse(
				status=Status(state="failed", message="The question is empty.", dev_msg="The question is empty."),
				question_id=question_id,
				question=question,
				chunks=[],
				setup=self.setup_info
			)
		if len(question) > self.max_question_length:
			message = f"The question is longer than {self.max_question_length} characters."
			logger.warning("Refused a question of %d characters", len(question))
			return RetrieveResponse(
				status=Status(state="failed", message=message, dev_msg=f"{message} It has {len(question)}."),
				question_id=question_id,
				question=question,
				chunks=[],
				setup=self.setup_info
			)

		# 2. Make the original query and retrieve
		loaded_setup = self.loaded_setup
		start_time = time.time()
		try:
			query = make_original_query(loaded_setup.query_args, question_id, question)
			query_hash = paths.get_query_hash(loaded_setup.query_args, question)
			with self.retrieval_lock:
				retrieved, _, _ = self.retrieval.retrieve(
					query,
					query_hash,
					loaded_setup.build_hash,
					loaded_setup.chunks,
					loaded_setup.embedding_model,
					loaded_setup.bm25_index,
					loaded_setup.dense_index,
					loaded_setup.dense_index_type,
					self.use_cache
				)
		except Exception as error:
			logger.exception("Retrieval failed for %s", question_id)
			return RetrieveResponse(
				status=Status(state="failed", message="Retrieval failed.", dev_msg=f"{type(error).__name__}: {error}"),
				question_id=question_id,
				question=question,
				chunks=[],
				setup=self.setup_info
			)

		# 3. Shape the chunks. Chunks count pages from 0, the response counts them from 1
		retrieved_chunks = []
		for position in range(len(retrieved.chunks)):
			chunk = retrieved.chunks[position]
			page_numbers = []
			for page_number in chunk.page_numbers:
				page_numbers.append(page_number + 1)
			retrieved_chunks.append(RetrievedChunk(
				rank=position + 1,
				chunk_id=chunk.chunk_id,
				document_id=chunk.chunk_id.split("_", 1)[0],
				text=chunk.chunk_texts,
				chunk_size=chunk.chunk_size,
				chunk_type=chunk.chunk_type,
				source=chunk.source,
				page_numbers=page_numbers
			))

		logger.info("Retrieved %s : %d chunks in %.2f s", question_id, len(retrieved_chunks), time.time() - start_time)
		return RetrieveResponse(
			status=Status(state="successful", message="", dev_msg="Retrieval: successful."),
			question_id=question_id,
			question=question,
			chunks=retrieved_chunks,
			setup=self.setup_info
		)
