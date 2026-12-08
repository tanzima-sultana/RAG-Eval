from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document as LangchainDocument
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough

from schema.chunk import Chunk
from schema.index import Bm25Index
from schema.retrieved import Retrieved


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


def fuse_retrieved_chunks(retrieved_results: list[Retrieved]) -> list[Chunk]:
	"""
	Input: retrieved_results, one Retrieved per query of a question.
	Output: one list of chunks, best first.
	What it does: merges the results with LangChain's reciprocal rank fusion.
	"""
	if len(retrieved_results) == 0:
		return []

	chunks_by_id = {}
	document_lists = []
	weights = []
	# LangChain needs one retriever per list, though fusing never calls them
	unused_retrievers = []
	for retrieved in retrieved_results:
		documents = []
		for chunk in retrieved.chunks:
			chunks_by_id[chunk.chunk_id] = chunk
			documents.append(LangchainDocument(page_content=chunk.chunk_texts, metadata={"chunk_id": chunk.chunk_id}))
		document_lists.append(documents)
		weights.append(1.0)
		unused_retrievers.append(RunnablePassthrough())

	fusion = EnsembleRetriever(retrievers=unused_retrievers, weights=weights, id_key="chunk_id")
	fused_documents = fusion.weighted_reciprocal_rank(document_lists)

	fused_chunks = []
	for document in fused_documents:
		fused_chunks.append(chunks_by_id[document.metadata["chunk_id"]])
	return fused_chunks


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
