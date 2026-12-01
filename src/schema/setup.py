import dataclasses

from src.common.args import QueryArgs, RetrievalArgs
from src.schema.chunk import Chunk
from src.schema.index import Bm25Index, FaissIndex
from src.schema.vectordb import VectorDb
from src.schema.query import Query
from src.schema.retrieved import Retrieved

@dataclasses.dataclass
class SetupScore:
	# The val queries the means are taken over
	queries_count: int
	mean_hit: float
	mean_recall: float
	mean_mrr: float
	mean_ndcg: float

@dataclasses.dataclass
class Setup:
	build_hash: str
	chunks: Chunk
	bm25_index: Bm25Index
	dense_index: FaissIndex | VectorDb
	dense_index_type: str 
	query_args: QueryArgs
	query_path: str 
	query_hash: str 
	query: Query
	retrieval_args: RetrievalArgs
	retrieved_path: str 
	retrieved_hash: str 
	retrieved: Retrieved
	score: SetupScore