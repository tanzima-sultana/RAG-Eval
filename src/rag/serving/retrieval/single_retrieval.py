from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document as LangchainDocument
from langchain_core.retrievers import BaseRetriever

from schema.chunk import Chunk
from schema.index import Bm25Index


def make_hybrid_retriever(dense_vector_store, bm25_index: Bm25Index, top_k: int) -> BaseRetriever:
	"""
	Input: dense_vector_store; bm25_index; top_k.
	Output: an EnsembleRetriever.
	What it does: joins dense and BM25 search with reciprocal rank fusion.
	"""
	dense_retriever = dense_vector_store.as_retriever(search_type="similarity", search_kwargs={"k": top_k})
	bm25_retriever = bm25_index.retriever.model_copy(update={"k": top_k})
	hybrid_retriever = EnsembleRetriever(retrievers=[dense_retriever, bm25_retriever], id_key="chunk_id")
	return hybrid_retriever


def documents_to_chunks(documents: list[LangchainDocument], chunks: dict[str, Chunk]) -> list[Chunk]:
	"""
	Input: documents, the found LangChain Documents, best first; chunks, a dict of chunk_id to Chunk of the build setup.
	Output: the Chunk of each Document, in the same order.
	What it does: looks up each Document's chunk id in chunks.
	"""
	found_chunks = []
	for document in documents:
		found_chunks.append(chunks[document.metadata["chunk_id"]])
	return found_chunks
