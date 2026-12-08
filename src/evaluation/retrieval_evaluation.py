import math

from common import constants
from schema.eval_sample import EvalSample
from schema.retrieved import Retrieved
from schema.retrieved_eval import RetrievedEval


class RetrievalEvaluation:
	def __init__(self, rerank_top_k: int):
		"""
		Input: rerank_top_k, the number of chunks to score.
		Output: nothing.
		What it does: keeps the number every result is scored on.
		"""
		self.rerank_top_k = rerank_top_k

	def evaluate(self, retrieved: Retrieved, eval_sample: EvalSample) -> RetrievedEval:
		"""
		Input: retrieved; eval_sample.
		Output: a RetrievedEval.
		What it does: scores the first rerank_top_k chunks: hit, precision, recall, MRR and nDCG.
		"""
		# 1. The chunks to score
		evaluated_chunks = retrieved.chunks[:self.rerank_top_k]

		# 2. The lowercase words of each context passage, and of all of them together
		passage_word_sets = []
		all_passage_words = set()
		for passage in eval_sample.context:
			passage_word_set = set(passage.lower().split())
			passage_word_sets.append(passage_word_set)
			all_passage_words.update(passage_word_set)

		# 3. Go over the chunks best first, collecting their words and counting the relevant ones
		relevant_count = 0
		first_relevant_rank = 0
		dcg = 0.0
		retrieved_words = set()
		for position in range(len(evaluated_chunks)):
			chunk = evaluated_chunks[position]
			document_id = chunk.chunk_id.split("_", 1)[0]
			if document_id not in eval_sample.doc_ids:
				continue

			chunk_word_set = set(chunk.chunk_texts.lower().split())
			if len(chunk_word_set) == 0:
				continue
			retrieved_words.update(chunk_word_set)

			is_relevant = False
			for passage_word_set in passage_word_sets:
				shared_words = chunk_word_set & passage_word_set
				overlap = len(shared_words) / len(chunk_word_set)
				if overlap >= constants.CHUNK_CONTEXT_OVERLAP_THRESHOLD:
					is_relevant = True
			if not is_relevant:
				continue

			rank = position + 1
			relevant_count = relevant_count + 1
			if first_relevant_rank == 0:
				first_relevant_rank = rank
			dcg = dcg + 1.0 / math.log2(rank + 1)

		# 4. The best order puts every relevant chunk found at the top
		ideal_dcg = 0.0
		for rank in range(1, relevant_count + 1):
			ideal_dcg = ideal_dcg + 1.0 / math.log2(rank + 1)

		# 5. Work out the metrics
		hit = 0
		mrr = 0.0
		ndcg = 0.0
		if relevant_count > 0:
			hit = 1
			mrr = 1.0 / first_relevant_rank
			ndcg = dcg / ideal_dcg

		recall = 0.0
		if len(all_passage_words) > 0:
			recall = len(all_passage_words & retrieved_words) / len(all_passage_words)

		retrieved_eval = RetrievedEval(
			hit=hit,
			precision=relevant_count / self.rerank_top_k,
			recall=recall,
			mrr=mrr,
			ndcg=ndcg,
			first_relevant_rank=first_relevant_rank
		)
		return retrieved_eval
