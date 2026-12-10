import dataclasses
import json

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
from schema.chunk import Chunk
from schema.index import Bm25Index


@dataclasses.dataclass
class LoadedSetup:
	# Everything one retrieval needs, loaded once from a best setup file
	dataset_name: str
	build_hash: str
	embedder_args: EmbedderArgs
	faiss_args: FaissArgs | None
	vectordb_args: VectorDbArgs | None
	# The setup's query settings with the query type set to original
	query_args: QueryArgs
	retrieval_args: RetrievalArgs
	retrieved_output_path: str
	chunks: dict[str, Chunk]
	embedding_model: object
	bm25_index: Bm25Index
	# "FAISS" or "VECTORDB"
	dense_index_type: str
	dense_index: object


def load_setup(setup_path: str) -> LoadedSetup:
	"""
	Input: setup_path, a best setup file.
	Output: a LoadedSetup.
	What it does: reads the file and loads its chunks, embedding model and indexes.
	"""
	with open(setup_path, encoding="utf-8") as f:
		saved_dict = json.load(f)
	setup_dict = saved_dict["setup"]

	# 1. The settings. The query type of the setup is replaced by original
	embedder_args = EmbedderArgs(**setup_dict["embedder_args"])
	retrieval_args = RetrievalArgs(**setup_dict["retrieval_args"])
	query_dict = setup_dict["query_args"]
	query_args = QueryArgs(
		query_llm_args=QueryLLMArgs(**query_dict["query_llm_args"]),
		query_type=constants.ORIGINAL_QUERY,
		n_multi_qus=query_dict["n_multi_qus"]
	)

	# 2. The chunks, the embedding model and the BM25 index
	chunks = load_chunks(setup_dict["chunk_path"], setup_dict["chunk_hash"])
	if chunks is None:
		raise FileNotFoundError(f"No saved chunks in {setup_dict['chunk_path']}. Run scripts/build.sh first.")
	embedding_model = make_embedding_model(embedder_args)
	bm25_index = load_bm25_index_from_path(setup_dict["bm25_index_path"])

	# 3. The dense index
	faiss_args = None
	vectordb_args = None
	dense_index_type = setup_dict["dense_index_type"]
	if dense_index_type == "FAISS":
		faiss_args = FaissArgs(**setup_dict["faiss_args"])
		dense_index = load_faiss_index_from_path(
			faiss_args.faiss_type,
			faiss_args.index_path,
			embedding_model,
			faiss_args.nprobe
		)
	elif dense_index_type == "VECTORDB":
		vectordb_args = VectorDbArgs(**setup_dict["vectordb_args"])
		dense_index = load_vectordb_from_path(
			vectordb_args.collection_name,
			embedding_model,
			vectordb_args.qdrant_url
		)
	else:
		raise ValueError(f"dense_index_type ({dense_index_type}) must be FAISS or VECTORDB.")

	return LoadedSetup(
		dataset_name=saved_dict["dataset_name"],
		build_hash=setup_dict["build_hash"],
		embedder_args=embedder_args,
		faiss_args=faiss_args,
		vectordb_args=vectordb_args,
		query_args=query_args,
		retrieval_args=retrieval_args,
		retrieved_output_path=setup_dict["retrieved_output_path"],
		chunks=chunks,
		embedding_model=embedding_model,
		bm25_index=bm25_index,
		dense_index_type=dense_index_type,
		dense_index=dense_index
	)
