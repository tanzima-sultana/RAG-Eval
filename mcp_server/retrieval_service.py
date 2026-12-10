import hashlib

from common import paths
from rag.serving.query.single_query import make_original_query
from rag.serving.retrieval.retrieval import Retrieval

from mcp_server.schema import RetrievedChunk
from mcp_server.schema import RetrieveResponse
from mcp_server.schema import SetupInfo
from mcp_server.schema import Status
from mcp_server.setup_loader import LoadedSetup


class RetrievalService:
	def __init__(self, loaded_setup: LoadedSetup, use_cache: bool):
		"""
		Input: loaded_setup; use_cache.
		Output: nothing.
		What it does: builds the retrieval layer and the setup information once.
		"""
		self.loaded_setup = loaded_setup
		self.use_cache = use_cache
		self.retrieval = Retrieval(loaded_setup.retrieval_args, loaded_setup.retrieved_output_path)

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

	def retrieve(self, question: str) -> RetrieveResponse:
		"""
		Input: question.
		Output: a RetrieveResponse.
		What it does: makes the original query of the question, retrieves its chunks and shapes the response.
		"""
		if question.strip() == "":
			return RetrieveResponse(
				status=Status(state="failed", message="The question is empty.", dev_msg="The question is empty."),
				question_id="",
				question=question,
				chunks=[],
				setup=self.setup_info
			)

		# The same question always gets the same id
		question_id = "mcp_" + hashlib.sha256(question.encode("utf-8")).hexdigest()[:12]
		loaded_setup = self.loaded_setup
		try:
			query = make_original_query(loaded_setup.query_args, question_id, question)
			query_hash = paths.get_query_hash(loaded_setup.query_args, question)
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
			return RetrieveResponse(
				status=Status(state="failed", message="Retrieval failed.", dev_msg=f"{type(error).__name__}: {error}"),
				question_id=question_id,
				question=question,
				chunks=[],
				setup=self.setup_info
			)

		retrieved_chunks = []
		for position in range(len(retrieved.chunks)):
			chunk = retrieved.chunks[position]
			# Chunks count pages from 0, the response counts them from 1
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

		return RetrieveResponse(
			status=Status(state="successful", message="", dev_msg="Retrieval: successful."),
			question_id=question_id,
			question=question,
			chunks=retrieved_chunks,
			setup=self.setup_info
		)
