import math

from common import constants
from schema.eval_sample import EvalSample
from schema.retrieved import Retrieved
from schema.retrieved_eval import RetrievedEval


class RetrievalEvaluation:
	def evaluate(self, retrieved: Retrieved, eval_sample: EvalSample) -> RetrievedEval:
		"""
		Input: retrieved, one Retrieved; eval_sample, the eval question it was retrieved for.
		Output: the one RetrievedEval of the retrieved, at chunk level.
		What it does: a chunk is relevant if its document is one of the eval sample's docs and at least
		CHUNK_CONTEXT_OVERLAP_THRESHOLD of its words are in one of the context passages. Goes over the chunks best
		first and works out hit, precision, recall, MRR, nDCG and the rank of the first relevant chunk. k is
		rerank_top_k with reranking, otherwise top_k, and missing chunks count as not relevant. Recall is the share of
		context passages found.
		"""
		# 1. The number of chunks the retrieval was asked for
		k = retrieved.top_k
		if retrieved.reranking:
			k = retrieved.rerank_top_k

		# 2. Split each context passage into its lowercase words
		passage_word_sets = []
		for passage in eval_sample.context:
			passage_word_sets.append(set(passage.lower().split()))

		# 3. Go over the chunks best first, counting the relevant ones and the passages they come from
		relevant_count = 0
		first_relevant_rank = 0
		dcg = 0.0
		found_passage_positions = set()
		for position in range(len(retrieved.chunks)):
			chunk = retrieved.chunks[position]
			document_id = chunk.chunk_id.split("_", 1)[0]
			if document_id not in eval_sample.doc_ids:
				continue

			chunk_word_set = set(chunk.chunk_texts.lower().split())
			if len(chunk_word_set) == 0:
				continue

			is_relevant = False
			for passage_position in range(len(passage_word_sets)):
				shared_words = chunk_word_set & passage_word_sets[passage_position]
				overlap = len(shared_words) / len(chunk_word_set)
				if overlap >= constants.CHUNK_CONTEXT_OVERLAP_THRESHOLD:
					is_relevant = True
					found_passage_positions.add(passage_position)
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
		if len(passage_word_sets) > 0:
			recall = len(found_passage_positions) / len(passage_word_sets)

		retrieved_eval = RetrievedEval(
			hit=hit,
			precision=relevant_count / k,
			recall=recall,
			mrr=mrr,
			ndcg=ndcg,
			first_relevant_rank=first_relevant_rank
		)
		return retrieved_eval
