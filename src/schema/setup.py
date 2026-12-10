import dataclasses

from common.args import EmbedderArgs
from common.args import FaissArgs
from common.args import QueryArgs
from common.args import RetrievalArgs
from common.args import VectorDbArgs
from schema.retrieved_eval import RetrievedEval


@dataclasses.dataclass
class Setup:
	# One setup and the scores of one query retrieved with it. Every query of one setup has the same setup_hash
	# The hash of the build hash, the query args and the retrieval args, without the scores
	setup_hash: str
	build_hash: str
	embedder_args: EmbedderArgs
	chunk_hash: str
	chunk_path: str
	bm25_index_path: str
	# FAISS or VECTORDB
	dense_index_type: str
	# The one of faiss_args and vectordb_args this setup does not use is None
	faiss_args: FaissArgs | None
	vectordb_args: VectorDbArgs | None
	query_args: QueryArgs
	query_output_path: str
	retrieval_args: RetrievalArgs
	retrieved_output_path: str
	retrieved_eval: RetrievedEval
	# The question the scores are of, used to pair setups question by question
	question_id: str


@dataclasses.dataclass
class SetupScore:
	# One setup and the means of its scores over all of its queries
	setup: Setup
	queries_count: int
	mean_chunk_hit: float
	mean_chunk_precision: float
	mean_passage_recall: float
	mean_chunk_mrr: float
	mean_chunk_ndcg: float
	# Over the questions with a hit only, None if there are none
	mean_chunk_first_relevant_rank: float | None
	mean_doc_hit: float
	mean_doc_precision: float
	mean_doc_recall: float
	mean_doc_mrr: float
	mean_doc_ndcg: float
	# Over the questions with a hit only, None if there are none
	mean_doc_first_relevant_rank: float | None
	# The Holm corrected p-value against the best setup, None for the best setup
	p_value: float | None
	# True if the setup is the best one or is not significantly different from it
	tied_with_best: bool
