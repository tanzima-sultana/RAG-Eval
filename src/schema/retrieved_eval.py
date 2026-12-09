import dataclasses


@dataclasses.dataclass
class LevelEval:
	# The scores of one Retrieved at one level, chunk level or doc level
	# 1 if at least one scored chunk is relevant, else 0
	hit: int
	# Share of the scored chunks that are relevant
	precision: float
	# Chunk level: relevant chunks found divided by the relevant chunks of the build
	# Doc level: expected documents found divided by the expected documents
	recall: float
	# 1 / rank of the first relevant chunk. 0 for a miss
	mrr: float
	# Rewards relevant chunks near the top
	ndcg: float
	# Rank of the first relevant chunk, from 1. 0 for a miss
	first_relevant_rank: int


@dataclasses.dataclass
class RetrievedEval:
	# The scores of one Retrieved at the two levels
	# Chunk level: a chunk is relevant if it is from an expected document and shares enough words with a context passage
	chunk_level: LevelEval
	# Doc level: a chunk is relevant if it is from an expected document
	doc_level: LevelEval
