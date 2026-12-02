import os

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
		and the end and the weakest in the middle, then writes each as a numbered block, "[n] file name, pages", followed by
		its text, and joins the blocks with a blank line between them. The number is the position in the new order, so [n]
		is chunk_ids[n - 1]. The file name is the source without its folder, and the pages are the saved page numbers plus 1.
		"""
		# 1. Turn each chunk into a LangChain Document, keeping its chunk id, source and pages
		documents = []
		for chunk in retrieved.chunks:
			document = LangchainDocument(
				page_content=chunk.chunk_texts,
				metadata={"chunk_id": chunk.chunk_id, "source": chunk.source, "page_numbers": chunk.page_numbers}
			)
			documents.append(document)

		# 2. Reorder the documents
		reordered_documents = LongContextReorder().transform_documents(documents)

		# 3. Write each document as a numbered block, in the new order
		chunk_ids = []
		blocks = []
		for document_index in range(len(reordered_documents)):
			document = reordered_documents[document_index]
			chunk_ids.append(document.metadata["chunk_id"])

			file_name = os.path.basename(document.metadata["source"])
			first_page = min(document.metadata["page_numbers"]) + 1
			last_page = max(document.metadata["page_numbers"]) + 1
			if first_page == last_page:
				pages_label = f"page {first_page}"
			else:
				pages_label = f"pages {first_page}-{last_page}"

			blocks.append(f"[{document_index + 1}] {file_name}, {pages_label}\n{document.page_content}")

		context = Context(
			question_id=retrieved.question_id,
			chunk_ids=chunk_ids,
			context_texts="\n\n".join(blocks)
		)
		return context
