import json
import os
import re

import yaml

from common import constants
from common.args import EmbedderArgs
from common.args import FaissArgs
from common.args import QueryArgs
from common.args import QueryLLMArgs
from common.args import RetrievalArgs
from common.args import OllamaArgs
from common.args import VectorDbArgs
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
from schema.citation import Citation
from schema.llm import LLMArgs
from schema.response import Response
from schema.retrieved import Retrieved


class Pipeline:
	def __init__(self, pipeline_config_path: str, best_setup_path: str):
		"""
		Input: pipeline_config_path, the path of the pipeline config file; best_setup_path, one best setup file the
		benchmark saved.
		Output: nothing.
		What it does: builds everything once, so every question reuses it. It reads the pipeline config file and the
		best setup file, then loads the chunks, the embedding model, the BM25 index and the dense index
		(FAISS or the vector DB) of the setup, then builds the query layer, with the query folder of the config, and the
		retrieval layer, with the retrieved folder of the setup, then the context, prompt and answer layers, the answer layer
		with the answer LLM and cache folder of the config.
		"""
		# 1. The pipeline config
		with open(pipeline_config_path, encoding="utf-8") as f:
			pipeline_config = yaml.safe_load(f)
		query_output_path = pipeline_config["inputs"]["query_output_path"]
		answer_output_path = pipeline_config["inputs"]["answer_output_path"]
		answer_llm_args = LLMArgs(
			llm_model=pipeline_config["answer_llm"]["model"],
			max_tokens=pipeline_config["answer_llm"]["max_tokens"],
			timeout_seconds=pipeline_config["answer_llm"]["timeout_seconds"]
		)
		ollama_args = OllamaArgs(
			ollama_api_base=pipeline_config["ollama"]["api_base"],
			ollama_context_length=pipeline_config["ollama"]["context_length"]
		)

		# 2. The best setup file. The args objects are rebuilt from its JSON
		with open(best_setup_path, encoding="utf-8") as f:
			best_setup_dict = json.load(f)
		setup_dict = best_setup_dict["setup"]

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
		self.build_hash = setup_dict["build_hash"]
		self.chunks = load_chunks(setup_dict["chunk_path"], setup_dict["chunk_hash"])
		if self.chunks is None:
			raise FileNotFoundError(f"No saved chunks in {setup_dict['chunk_path']}. Run scripts/build.sh first.")
		self.embedding_model = make_embedding_model(embedder_args)
		self.bm25_index = load_bm25_index_from_path(setup_dict["bm25_index_path"])

		# 4. The dense index of the setup
		self.dense_index_type = setup_dict["dense_index_type"]
		if self.dense_index_type == "FAISS":
			self.dense_index = load_faiss_index_from_path(
				faiss_args.faiss_type,
				faiss_args.index_path,
				self.embedding_model
			)
		elif self.dense_index_type == "VECTORDB":
			self.dense_index = load_vectordb_from_path(
				vectordb_args.collection_name,
				self.embedding_model,
				vectordb_args.qdrant_url
			)
		else:
			raise ValueError(f"dense_index_type ({self.dense_index_type}) must be FAISS or VECTORDB.")

		# 5. The query layer
		self.query_transformation = QueryTransformation(query_args, query_output_path)

		# 6. The retrieval layer
		self.retrieval = Retrieval(retrieval_args, retrieved_output_path)

		# 7. The context, prompt and answer layers
		self.context_builder = ContextBuilder()
		self.prompt_builder = PromptBuilder()
		self.answer_generator = AnswerGenerator(answer_llm_args, ollama_args, answer_output_path)

	def invoke(self, qus_id: str, qus: str) -> Response:
		"""
		Input: qus_id, the id of one question; qus, its text.
		Output: one Response with the answer text, its citations and the retrieved context texts. The answer is "I do not
		know" and the citations and contexts are empty lists if nothing was retrieved or any step failed.
		What it does: makes the queries of the question, retrieves each one, joins their chunks in query order keeping each
		chunk once, then builds the context, the prompt and the answer. It then finds the [n] markers in the answer and
		makes a Citation for each, from the chunk of block n: its file name and its pages plus 1. A marker with no block
		is left out. It never raises: an error in any step is printed and the default Response is returned.
		"""
		default_ans = "I do not know"
		generated_ans = ""

		try:
			queries, query_hashes, query_paths = self.query_transformation.query(qus_id, qus)

			# 1. Retrieve each query, one at a time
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
					self.dense_index_type
				)
				retrieved_results.append(retrieve_result[0])

			# 2. Join the chunks of the queries in query order, each chunk once
			retrieved = None
			if len(retrieved_results) > 0:
				joined_chunks_by_id = {}
				for retrieved_result in retrieved_results:
					for chunk in retrieved_result.chunks:
						if chunk.chunk_id not in joined_chunks_by_id:
							joined_chunks_by_id[chunk.chunk_id] = chunk

				first_retrieved = retrieved_results[0]
				retrieved = Retrieved(
					question_id=first_retrieved.question_id,
					reranking=first_retrieved.reranking,
					top_k=first_retrieved.top_k,
					rerank_top_k=first_retrieved.rerank_top_k,
					chunks=list(joined_chunks_by_id.values())
				)
			if not retrieved:
				return Response(question_id=qus_id, answer_texts=default_ans, citations=[], retrieved_context_texts=[])

			# 3. Context
			context = self.context_builder.context(retrieved)
			retrieved_context_texts = []
			for chunk in retrieved.chunks:
				retrieved_context_texts.append(chunk.chunk_texts)

			# 4. Prompt
			prompt = self.prompt_builder.prompt(context, qus)

			# 5. Answer generation
			answer = self.answer_generator.answer(prompt)
			generated_ans = answer.answer_texts

			# 6. Citations: each [n] marker once, in the order it first appears, from the chunk of block n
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

			response = Response(
				question_id=qus_id,
				answer_texts=generated_ans,
				citations=citations,
				retrieved_context_texts=retrieved_context_texts
			)
			return response
		except Exception as error:
			print(f"Pipeline error : {type(error).__name__} : {error}")
			return Response(question_id=qus_id, answer_texts=default_ans, citations=[], retrieved_context_texts=[])
