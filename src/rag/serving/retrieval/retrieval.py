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
		Input: retrieval_args, the retrieval settings of one reranking value; retrieved_output_path, the one folder every
		retrieved result is saved in; retrieval_benchmark_args, the benchmark's retrieval settings, None when the layer
		is not run by the benchmark, as in the API.
		Output: nothing.
		What it does: stores them, validates the settings, creates the folder, then builds the cross-encoder reranker
		once, only with reranking, so every query reuses it.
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
		dense_index_type: str
	) -> tuple[Retrieved, str, str]:
		"""
		Input: query, one Query; query_hash, its hash from the query layer; build_hash, the build setup searched; chunks,
		a dict of chunk_id to Chunk of that setup; embedding_model, the embedding model of the build manifest;
		bm25_index, the BM25 index; dense_index, the FaissIndex or VectorDb; dense_index_type, its type.
		Output: (Retrieved, hash, path) of the query.
		What it does: checks the input and that the embedding model has the same model name as the one in the dense
		index, loads the saved result if there is one, otherwise searches the hybrid retriever with the query text and
		keeps the first top_k chunks, then with reranking reranks them against the original question and keeps the best
		rerank_top_k, and saves and returns the result.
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
		retrieved_hash = paths.get_retrieved_hash(build_hash, self.retrieval_args, query_hash)
		retrieved_path = paths.get_retrieved_file_path(self.retrieved_output_path, retrieved_hash)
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
		save_retrieved(retrieved_path, retrieved)
		return retrieved, retrieved_hash, retrieved_path
