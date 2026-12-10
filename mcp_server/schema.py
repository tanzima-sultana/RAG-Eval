import dataclasses


@dataclasses.dataclass
class Status:
	# "successful" or "failed"
	state: str
	# The text shown to the agent, "" when successful
	message: str
	# The text for the developer, with the error if one was raised
	dev_msg: str


@dataclasses.dataclass
class RetrievedChunk:
	# Position in this result, from 1, best first
	rank: int
	chunk_id: str
	document_id: str
	text: str
	# Size in tokens of the embedding model
	chunk_size: int
	# fixed, sentence or semantic
	chunk_type: str
	# The original file path
	source: str
	# The pages the chunk covers, counted from 1
	page_numbers: list[int]


@dataclasses.dataclass
class SetupInfo:
	dataset_name: str
	embedding_model: str
	# "FAISS" or "VECTORDB"
	dense_index_type: str
	# Set for FAISS, otherwise None
	faiss_type: str | None
	nprobe: int | None
	# Set for VECTORDB, otherwise None
	collection_name: str | None
	reranking: bool
	top_k: int
	rerank_top_k: int
	cross_encoder_model: str


@dataclasses.dataclass
class RetrieveResponse:
	status: Status
	question_id: str
	question: str
	chunks: list[RetrievedChunk]
	setup: SetupInfo
