import math

from common import constants
from schema.chunk import Chunk
from schema.eval_sample import EvalSample
from schema.retrieved import Retrieved
from schema.retrieved_eval import LevelEval
from schema.retrieved_eval import RetrievedEval


class RetrievalEvaluation:
	def __init__(self, rerank_top_k: int):
		"""
		Input: rerank_top_k, the number of chunks to score.
		Output: nothing.
		What it does: keeps the number every result is scored on, and an empty store of each question's relevant chunk ids.
		"""
		self.rerank_top_k = rerank_top_k
		self.relevant_chunk_ids_by_question_id = {}

	def evaluate(self, retrieved: Retrieved, eval_sample: EvalSample, build_chunks: dict[str, Chunk]) -> RetrievedEval:
		"""
		Input: retrieved; eval_sample; build_chunks, a dict of chunk_id to Chunk for every chunk of the build.
		Output: a RetrievedEval.
		What it does: scores the first rerank_top_k chunks at chunk level and at doc level.
		"""
		chunk_level = self.evaluate_chunk_level(retrieved, eval_sample, build_chunks)
		doc_level = self.evaluate_doc_level(retrieved, eval_sample)

		retrieved_eval = RetrievedEval(
			chunk_level=chunk_level,
			doc_level=doc_level
		)
		return retrieved_eval

	def evaluate_chunk_level(self, retrieved: Retrieved, eval_sample: EvalSample, build_chunks: dict[str, Chunk]) -> LevelEval:
		"""
		Input: retrieved; eval_sample; build_chunks, a dict of chunk_id to Chunk for every chunk of the build.
		Output: a LevelEval at chunk level.
		What it does: a chunk is relevant if it is from an expected document and shares enough words with a context passage.
		"""
		# 1. The relevant chunk ids of the whole build, found once per question
		if eval_sample.id not in self.relevant_chunk_ids_by_question_id:
			passage_word_sets = []
			for passage in eval_sample.context:
				passage_word_set = set(passage.lower().split())
				passage_word_sets.append(passage_word_set)

			relevant_chunk_ids = set()
			for chunk in build_chunks.values():
				document_id = chunk.chunk_id.split("_", 1)[0]
				if document_id not in eval_sample.doc_ids:
					continue

				chunk_word_set = set(chunk.chunk_texts.lower().split())
				if len(chunk_word_set) == 0:
					continue

				for passage_word_set in passage_word_sets:
					shared_words = chunk_word_set & passage_word_set
					overlap = len(shared_words) / len(chunk_word_set)
					if overlap >= constants.CHUNK_CONTEXT_OVERLAP_THRESHOLD:
						relevant_chunk_ids.add(chunk.chunk_id)
			self.relevant_chunk_ids_by_question_id[eval_sample.id] = relevant_chunk_ids

		relevant_chunk_ids = self.relevant_chunk_ids_by_question_id[eval_sample.id]

		# 2. Go over the scored chunks best first, counting the relevant ones
		evaluated_chunks = retrieved.chunks[:self.rerank_top_k]
		relevant_count = 0
		first_relevant_rank = 0
		dcg = 0.0
		found_chunk_ids = set()
		for position in range(len(evaluated_chunks)):
			chunk = evaluated_chunks[position]
			if chunk.chunk_id not in relevant_chunk_ids:
				continue

			rank = position + 1
			relevant_count = relevant_count + 1
			if first_relevant_rank == 0:
				first_relevant_rank = rank
			dcg = dcg + 1.0 / math.log2(rank + 1)
			found_chunk_ids.add(chunk.chunk_id)

		# 3. The best order puts every relevant chunk found at the top
		ideal_dcg = 0.0
		for rank in range(1, relevant_count + 1):
			ideal_dcg = ideal_dcg + 1.0 / math.log2(rank + 1)

		# 4. Work out the metrics
		hit = 0
		mrr = 0.0
		ndcg = 0.0
		if relevant_count > 0:
			hit = 1
			mrr = 1.0 / first_relevant_rank
			ndcg = dcg / ideal_dcg

		recall = 0.0
		if len(relevant_chunk_ids) > 0:
			recall = len(found_chunk_ids) / len(relevant_chunk_ids)

		level_eval = LevelEval(
			hit=hit,
			precision=relevant_count / self.rerank_top_k,
			recall=recall,
			mrr=mrr,
			ndcg=ndcg,
			first_relevant_rank=first_relevant_rank
		)
		return level_eval

	def evaluate_doc_level(self, retrieved: Retrieved, eval_sample: EvalSample) -> LevelEval:
		"""
		Input: retrieved; eval_sample.
		Output: a LevelEval at doc level.
		What it does: a chunk is relevant if it is from an expected document. Recall is the expected documents found.
		"""
		# 1. Go over the scored chunks best first, counting the relevant ones
		expected_document_ids = set(eval_sample.doc_ids)
		evaluated_chunks = retrieved.chunks[:self.rerank_top_k]
		relevant_count = 0
		first_relevant_rank = 0
		dcg = 0.0
		found_document_ids = set()
		for position in range(len(evaluated_chunks)):
			chunk = evaluated_chunks[position]
			document_id = chunk.chunk_id.split("_", 1)[0]
			if document_id not in expected_document_ids:
				continue

			rank = position + 1
			relevant_count = relevant_count + 1
			if first_relevant_rank == 0:
				first_relevant_rank = rank
			dcg = dcg + 1.0 / math.log2(rank + 1)
			found_document_ids.add(document_id)

		# 2. The best order puts every relevant chunk found at the top
		ideal_dcg = 0.0
		for rank in range(1, relevant_count + 1):
			ideal_dcg = ideal_dcg + 1.0 / math.log2(rank + 1)

		# 3. Work out the metrics
		hit = 0
		mrr = 0.0
		ndcg = 0.0
		if relevant_count > 0:
			hit = 1
			mrr = 1.0 / first_relevant_rank
			ndcg = dcg / ideal_dcg

		recall = 0.0
		if len(expected_document_ids) > 0:
			recall = len(found_document_ids) / len(expected_document_ids)

		level_eval = LevelEval(
			hit=hit,
			precision=relevant_count / self.rerank_top_k,
			recall=recall,
			mrr=mrr,
			ndcg=ndcg,
			first_relevant_rank=first_relevant_rank
		)
		return level_eval
