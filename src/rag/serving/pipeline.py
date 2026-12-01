import json
import os

import yaml

from common import constants
from common.args import EmbedderArgs
from common.args import FaissArgs
from common.args import QueryArgs
from common.args import QueryLLMArgs
from common.args import RetrievalArgs
from common.args import VectorDbArgs
from rag.build.chunking.cache import load_chunks
from rag.build.embedding.embedding import make_embedding_model
from rag.build.indexing.bm25_indexing import load_bm25_index_from_path
from rag.build.indexing.faiss_indexing import load_faiss_index_from_path
from rag.build.indexing.vectordb.qdrant import load_vectordb_from_path
from rag.serving.query.query import QueryTransformation
from rag.serving.retrieval.retrieval import Retrieval


# The fixed path of the pipeline config: config/pipeline_config.yaml in the repo root
PIPELINE_CONFIG_PATH = os.path.join(
	os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
	"config",
	"pipeline_config.yaml"
)


class Pipeline:
	def __init__(self, best_setup_path: str):
		"""
		Input: best_setup_path, one best setup file the benchmark saved.
		Output: nothing.
		What it does: builds everything once, so every question reuses it. It reads the pipeline config from its fixed
		path and the best setup file, then loads the chunks, the embedding model, the BM25 index and the dense index
		(FAISS or the vector DB) of the setup, then builds the query layer, with the query folder of the config, and the
		retrieval layer, with the retrieved folder of the setup. The context, prompt and answer layers are None until
		they are built.
		"""
		# 1. The pipeline config
		with open(PIPELINE_CONFIG_PATH, encoding="utf-8") as f:
			pipeline_config = yaml.safe_load(f)
		query_output_path = pipeline_config["inputs"]["query_output_path"]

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

		# 7. The context, prompt and answer layers, not built yet
		self.context = None
		self.prompt = None
		self.answer = None

	def invoke(self, qus_id: str, qus: str) -> None:
		"""
		Input: qus_id, the id of one question; qus, its text.
		Output: nothing.
		What it does: makes the queries of the question with the query layer, then retrieves the chunks of each query
		with the retrieval layer, one query at a time. A HyDE query the LLM refused to write is not retrieved.
		"""
		queries, query_hashes, query_paths = self.query_transformation.query(qus_id, qus)

		for query_index in range(len(queries)):
			query = queries[query_index]

			if query.query_type == constants.HYDE_QUERY and query.transformed_query == constants.I_DONT_KNOW:
				continue

			self.retrieval.retrieve(
				query,
				query_hashes[query_index],
				self.build_hash,
				self.chunks,
				self.embedding_model,
				self.bm25_index,
				self.dense_index,
				self.dense_index_type
			)
