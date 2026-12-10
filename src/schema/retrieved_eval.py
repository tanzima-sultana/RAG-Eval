import dataclasses


@dataclasses.dataclass
class LevelEval:
	# The doc level scores of one Retrieved
	# 1 if at least one scored chunk is relevant, else 0
	hit: int
	# Share of the scored chunks that are relevant
	precision: float
	# Expected documents found divided by the expected documents
	recall: float
	# 1 / rank of the first relevant chunk. 0 for a miss
	mrr: float
	# Rewards relevant chunks near the top
	ndcg: float
	# Rank of the first relevant chunk, from 1. 0 for a miss
	first_relevant_rank: int


@dataclasses.dataclass
class ChunkEval:
	# The chunk level scores of one Retrieved
	# 1 if at least one scored chunk is relevant, else 0
	hit: int
	# Share of the scored chunks that are relevant
	precision: float
	# Context passages the scored chunks cover together, divided by the context passages
	passage_recall: float
	# 1 / rank of the first relevant chunk. 0 for a miss
	mrr: float
	# Rewards relevant chunks near the top, against the best order of the build's relevant chunks
	ndcg: float
	# Rank of the first relevant chunk, from 1. 0 for a miss
	first_relevant_rank: int


@dataclasses.dataclass
class RetrievedEval:
	# The scores of one Retrieved at the two levels
	# Chunk level: a chunk is relevant if it is from an expected document and shares enough word pairs with a passage
	chunk_level: ChunkEval
	# Doc level: a chunk is relevant if it is from an expected document
	doc_level: LevelEval
