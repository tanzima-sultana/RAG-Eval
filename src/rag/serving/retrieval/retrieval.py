import os

from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_core.embeddings import Embeddings

from common import constants
from common import paths
from common.args import RetrievalArgs
from common.args import RetrievalBenchmarkArgs
from rag.serving.retrieval.cache import load_retrieved
from rag.serving.retrieval.cache import save_retrieved
from rag.serving.retrieval.single_retrieval import documents_to_chunks
from rag.serving.retrieval.single_retrieval import make_hybrid_retriever
from schema.chunk import Chunk
from schema.index import Bm25Index
from schema.query import Query
from schema.retrieved import Retrieved


class Retrieval:
	def __init__(self, retrieval_args: RetrievalArgs, retrieved_output_path: str, retrieval_benchmark_args: RetrievalBenchmarkArgs | None = None):
		"""
		Input: retrieval_args; retrieved_output_path; retrieval_benchmark_args.
		Output: nothing.
		What it does: validates the settings and builds the reranker once.
		"""
		self.retrieval_args = retrieval_args
		self.retrieved_output_path = retrieved_output_path
		self.retrieval_benchmark_args = retrieval_benchmark_args

		# 1. Validate the settings before anything is built
		self.validate()

		# 2. The folder the retrieved results are saved in
		os.makedirs(retrieved_output_path, exist_ok=True)

		# 3. The cross-encoder reranker, only with reranking
		self.reranker = None
		if retrieval_args.reranking:
			cross_encoder = HuggingFaceCrossEncoder(model_name=retrieval_args.cross_encoder_model)
			self.reranker = CrossEncoderReranker(model=cross_encoder, top_n=retrieval_args.rerank_top_k)

	def validate(self) -> None:
		"""
		Input: none.
		Output: nothing.
		What it does: raises ValueError if top_k or rerank_top_k is less than 1, if rerank_top_k is more than top_k, or
		if reranking is on and the cross-encoder model is empty.
		"""
		retrieval_args = self.retrieval_args

		if retrieval_args.top_k < 1:
			raise ValueError(f"top_k ({retrieval_args.top_k}) must be at least 1.")
		if retrieval_args.rerank_top_k < 1:
			raise ValueError(f"rerank_top_k ({retrieval_args.rerank_top_k}) must be at least 1.")
		if retrieval_args.rerank_top_k > retrieval_args.top_k:
			raise ValueError(
				f"rerank_top_k ({retrieval_args.rerank_top_k}) must not be more than top_k ({retrieval_args.top_k}), "
				"since the reranker only reorders the top_k chunks."
			)
		if retrieval_args.reranking and retrieval_args.cross_encoder_model.strip() == "":
			raise ValueError("cross_encoder_model is empty. Give it when reranking is on.")

	def retrieve(
		self,
		query: Query,
		query_hash: str,
		build_hash: str,
		chunks: dict[str, Chunk],
		embedding_model: Embeddings,
		bm25_index: Bm25Index,
		dense_index,
		dense_index_type: str,
		use_cache: bool = True
	) -> tuple[Retrieved, str, str]:
		"""
		Input: query; its hash; build_hash; chunks; embedding_model; the indexes; use_cache, False to neither read nor save.
		Output: (Retrieved, hash, path).
		What it does: loads the saved result, or searches, reranks if on, and saves it.
		"""
		# 1. Validate the input
		if query.transformed_query.strip() == "":
			raise ValueError(f"The query of {query.question_id} is empty.")
		index_model_name = dense_index.vector_store.embeddings.model_name
		if embedding_model.model_name != index_model_name:
			raise ValueError(
				f"The embedding model ({embedding_model.model_name}) is not the model of the {dense_index_type} index "
				f"({index_model_name})."
			)

		# 2. Load the saved result
		nprobe = None
		if dense_index_type == "FAISS" and dense_index.index_type == constants.FAISS_IVF_INDEX:
			nprobe = dense_index.vector_store.index.nprobe
		transformed_query = None
		if query.query_type == constants.REWRITTEN_QUERY or query.query_type == constants.HYDE_QUERY:
			transformed_query = query.transformed_query
		retrieved_hash = paths.get_retrieved_hash(build_hash, self.retrieval_args, query_hash, nprobe, transformed_query)
		retrieved_path = paths.get_retrieved_file_path(self.retrieved_output_path, retrieved_hash)
		retrieved = None
		if use_cache:
			retrieved = load_retrieved(retrieved_path, query.question_id)
		if retrieved is not None:
			return retrieved, retrieved_hash, retrieved_path

		# 3. Search the hybrid retriever and keep the first top_k chunks
		top_k = self.retrieval_args.top_k
		hybrid_retriever = make_hybrid_retriever(dense_index.vector_store, bm25_index, top_k)
		documents = hybrid_retriever.invoke(query.transformed_query)
		documents = documents[:top_k]

		# 4. With reranking, rerank against the original question and keep the best rerank_top_k
		rerank_top_k = 0
		if self.retrieval_args.reranking:
			rerank_top_k = self.retrieval_args.rerank_top_k
			if len(documents) > 0:
				documents = list(self.reranker.compress_documents(documents, query.original_question))

		# 5. Save and return the result
		retrieved = Retrieved(
			question_id=query.question_id,
			reranking=self.retrieval_args.reranking,
			top_k=top_k,
			rerank_top_k=rerank_top_k,
			chunks=documents_to_chunks(documents, chunks)
		)
		if use_cache:
			save_retrieved(retrieved_path, retrieved)
		return retrieved, retrieved_hash, retrieved_path
