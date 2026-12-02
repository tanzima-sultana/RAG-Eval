from langchain_community.document_transformers import LongContextReorder
from langchain_core.documents import Document as LangchainDocument

from schema.context import Context
from schema.retrieved import Retrieved


class ContextBuilder:
	def context(self, retrieved: Retrieved) -> Context:
		"""
		Input: retrieved, one Retrieved holding the chunks of one question, best first.
		Output: the Context of the question.
		What it does: reorders the chunks with LangChain's LongContextReorder, which puts the best chunks at the start
		and the end and the weakest in the middle, then joins their texts with a blank line between them.
		"""
		# 1. Turn each chunk into a LangChain Document, keeping its chunk id
		documents = []
		for chunk in retrieved.chunks:
			document = LangchainDocument(page_content=chunk.chunk_texts, metadata={"chunk_id": chunk.chunk_id})
			documents.append(document)

		# 2. Reorder the documents
		reordered_documents = LongContextReorder().transform_documents(documents)

		# 3. Read the chunk ids and texts back in the new order
		chunk_ids = []
		chunk_texts = []
		for document in reordered_documents:
			chunk_ids.append(document.metadata["chunk_id"])
			chunk_texts.append(document.page_content)

		context = Context(
			question_id=retrieved.question_id,
			chunk_ids=chunk_ids,
			context_texts="\n\n".join(chunk_texts)
		)
		return context
