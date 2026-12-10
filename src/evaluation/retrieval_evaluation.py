import math
import re

from common import constants
from schema.chunk import Chunk
from schema.eval_sample import EvalSample
from schema.retrieved import Retrieved
from schema.retrieved_eval import ChunkEval
from schema.retrieved_eval import LevelEval
from schema.retrieved_eval import RetrievedEval


def make_word_units(text: str) -> tuple[set, set]:
	"""
	Input: text.
	Output: (words, word pairs), each a set.
	What it does: lowercases, drops punctuation and articles, and takes the commas out of numbers.
	"""
	words = []
	for token in re.findall(constants.EVAL_TOKEN_PATTERN, text.lower()):
		word = token.replace(",", "")
		if word in constants.EVAL_ARTICLES:
			continue
		words.append(word)

	word_pairs = set()
	for position in range(len(words) - 1):
		word_pairs.add((words[position], words[position + 1]))
	return set(words), word_pairs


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
		doc_level = self.evaluate_doc_level(retrieved, eval_sample, build_chunks)

		retrieved_eval = RetrievedEval(
			chunk_level=chunk_level,
			doc_level=doc_level
		)
		return retrieved_eval

	def evaluate_chunk_level(self, retrieved: Retrieved, eval_sample: EvalSample, build_chunks: dict[str, Chunk]) -> ChunkEval:
		"""
		Input: retrieved; eval_sample; build_chunks.
		Output: a ChunkEval.
		What it does: matches chunks to the context passages by word pairs and scores the first rerank_top_k chunks.
		"""
		# 1. The words and word pairs of each context passage
		passage_units = []
		for passage in eval_sample.context:
			passage_units.append(make_word_units(passage))

		# 2. The relevant chunk ids of the whole build, found once per question
		if eval_sample.id not in self.relevant_chunk_ids_by_question_id:
			relevant_chunk_ids = set()
			for chunk in build_chunks.values():
				document_id = chunk.chunk_id.split("_", 1)[0]
				if document_id not in eval_sample.doc_ids:
					continue

				chunk_words, chunk_word_pairs = make_word_units(chunk.chunk_texts)
				for passage_words, passage_word_pairs in passage_units:
					# A passage without word pairs is matched on its words
					passage_set = passage_word_pairs
					chunk_set = chunk_word_pairs
					if len(passage_word_pairs) == 0:
						passage_set = passage_words
						chunk_set = chunk_words
					if len(passage_set) == 0:
						continue

					shared = passage_set & chunk_set
					if len(shared) / len(passage_set) >= constants.CHUNK_CONTEXT_OVERLAP_THRESHOLD:
						relevant_chunk_ids.add(chunk.chunk_id)
					if len(passage_word_pairs) > 0 and len(chunk_word_pairs) >= constants.MIN_CHUNK_BIGRAMS:
						if len(shared) / len(chunk_word_pairs) >= constants.CHUNK_CONTEXT_OVERLAP_THRESHOLD:
							relevant_chunk_ids.add(chunk.chunk_id)
			self.relevant_chunk_ids_by_question_id[eval_sample.id] = relevant_chunk_ids

		relevant_chunk_ids = self.relevant_chunk_ids_by_question_id[eval_sample.id]

		# 3. Go over the scored chunks best first, counting the relevant ones and joining the expected documents' words
		evaluated_chunks = retrieved.chunks[:self.rerank_top_k]
		relevant_count = 0
		first_relevant_rank = 0
		dcg = 0.0
		found_words = set()
		found_word_pairs = set()
		for position in range(len(evaluated_chunks)):
			chunk = evaluated_chunks[position]
			document_id = chunk.chunk_id.split("_", 1)[0]
			if document_id in eval_sample.doc_ids:
				chunk_words, chunk_word_pairs = make_word_units(chunk.chunk_texts)
				found_words.update(chunk_words)
				found_word_pairs.update(chunk_word_pairs)

			if chunk.chunk_id not in relevant_chunk_ids:
				continue

			rank = position + 1
			relevant_count = relevant_count + 1
			if first_relevant_rank == 0:
				first_relevant_rank = rank
			dcg = dcg + 1.0 / math.log2(rank + 1)

		# 4. The passages the scored chunks cover together
		covered_count = 0
		for passage_words, passage_word_pairs in passage_units:
			passage_set = passage_word_pairs
			found_set = found_word_pairs
			if len(passage_word_pairs) == 0:
				passage_set = passage_words
				found_set = found_words
			if len(passage_set) == 0:
				continue
			if len(passage_set & found_set) / len(passage_set) >= constants.CHUNK_CONTEXT_OVERLAP_THRESHOLD:
				covered_count = covered_count + 1

		passage_recall = 0.0
		if len(passage_units) > 0:
			passage_recall = covered_count / len(passage_units)

		# 5. The best order puts as many of the build's relevant chunks at the top as fit
		ideal_dcg = 0.0
		for rank in range(1, min(self.rerank_top_k, len(relevant_chunk_ids)) + 1):
			ideal_dcg = ideal_dcg + 1.0 / math.log2(rank + 1)

		# 6. Work out the metrics
		hit = 0
		mrr = 0.0
		ndcg = 0.0
		if relevant_count > 0:
			hit = 1
			mrr = 1.0 / first_relevant_rank
			ndcg = dcg / ideal_dcg

		chunk_eval = ChunkEval(
			hit=hit,
			precision=relevant_count / self.rerank_top_k,
			passage_recall=passage_recall,
			mrr=mrr,
			ndcg=ndcg,
			first_relevant_rank=first_relevant_rank
		)
		return chunk_eval

	def evaluate_doc_level(self, retrieved: Retrieved, eval_sample: EvalSample, build_chunks: dict[str, Chunk]) -> LevelEval:
		"""
		Input: retrieved; eval_sample; build_chunks.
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

		# 2. The best order puts as many of the expected documents' chunks at the top as fit
		build_relevant_count = 0
		for chunk_id in build_chunks:
			if chunk_id.split("_", 1)[0] in expected_document_ids:
				build_relevant_count = build_relevant_count + 1
		ideal_dcg = 0.0
		for rank in range(1, min(self.rerank_top_k, build_relevant_count) + 1):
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
