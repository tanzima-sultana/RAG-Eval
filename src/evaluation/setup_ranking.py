import dataclasses
import json
import os

import numpy

from common import constants
from common import paths
from schema.setup import Setup
from schema.setup import SetupScore


def rank_setups(setups: list[Setup], n_top_setups: int, output_path: str, dataset_name: str) -> list[str]:
	"""
	Input: setups; n_top_setups; output_path; dataset_name.
	Output: the file paths of the best setups, best first.
	What it does: ranks by passage recall, chunk nDCG, doc hit; tests ties with the best; saves the top ones.
	"""
	if n_top_setups < 1:
		raise ValueError(f"n_top_setups ({n_top_setups}) must be at least 1.")

	# 1. Group the entries by their setup hash, keeping the order the setups first appear in
	setup_hashes = []
	setups_by_hash = {}
	for setup in setups:
		if setup.setup_hash not in setups_by_hash:
			setup_hashes.append(setup.setup_hash)
			setups_by_hash[setup.setup_hash] = []
		setups_by_hash[setup.setup_hash].append(setup)

	# 2. The scores of each setup, per metric and per question, and their means
	metric_names = [
		"chunk_hit", "chunk_precision", "passage_recall", "chunk_mrr", "chunk_ndcg", "chunk_first_relevant_rank",
		"doc_hit", "doc_precision", "doc_recall", "doc_mrr", "doc_ndcg", "doc_first_relevant_rank"
	]
	setup_scores = []
	values_by_setup_hash = {}
	recall_by_setup_hash = {}
	question_ids = []
	known_question_ids = set()
	for setup_hash in setup_hashes:
		grouped_setups = setups_by_hash[setup_hash]
		values = {}
		for metric_name in metric_names:
			values[metric_name] = []
		recall_by_question_id = {}
		for grouped_setup in grouped_setups:
			question_id = grouped_setup.question_id
			if question_id in recall_by_question_id:
				raise ValueError(f"Setup {setup_hash} has question {question_id} twice.")
			if question_id not in known_question_ids:
				known_question_ids.add(question_id)
				question_ids.append(question_id)

			chunk_level = grouped_setup.retrieved_eval.chunk_level
			recall_by_question_id[question_id] = chunk_level.passage_recall
			values["chunk_hit"].append(chunk_level.hit)
			values["chunk_precision"].append(chunk_level.precision)
			values["passage_recall"].append(chunk_level.passage_recall)
			values["chunk_mrr"].append(chunk_level.mrr)
			values["chunk_ndcg"].append(chunk_level.ndcg)
			# A miss has no rank, so it is left out of the mean rank
			if chunk_level.first_relevant_rank > 0:
				values["chunk_first_relevant_rank"].append(chunk_level.first_relevant_rank)

			doc_level = grouped_setup.retrieved_eval.doc_level
			values["doc_hit"].append(doc_level.hit)
			values["doc_precision"].append(doc_level.precision)
			values["doc_recall"].append(doc_level.recall)
			values["doc_mrr"].append(doc_level.mrr)
			values["doc_ndcg"].append(doc_level.ndcg)
			if doc_level.first_relevant_rank > 0:
				values["doc_first_relevant_rank"].append(doc_level.first_relevant_rank)

		means = {}
		for metric_name in metric_names:
			means[metric_name] = None
			if len(values[metric_name]) > 0:
				means[metric_name] = sum(values[metric_name]) / len(values[metric_name])

		values_by_setup_hash[setup_hash] = values
		recall_by_setup_hash[setup_hash] = recall_by_question_id
		setup_scores.append(SetupScore(
			setup=grouped_setups[0],
			queries_count=len(grouped_setups),
			mean_chunk_hit=means["chunk_hit"],
			mean_chunk_precision=means["chunk_precision"],
			mean_passage_recall=means["passage_recall"],
			mean_chunk_mrr=means["chunk_mrr"],
			mean_chunk_ndcg=means["chunk_ndcg"],
			mean_chunk_first_relevant_rank=means["chunk_first_relevant_rank"],
			mean_doc_hit=means["doc_hit"],
			mean_doc_precision=means["doc_precision"],
			mean_doc_recall=means["doc_recall"],
			mean_doc_mrr=means["doc_mrr"],
			mean_doc_ndcg=means["doc_ndcg"],
			mean_doc_first_relevant_rank=means["doc_first_relevant_rank"],
			p_value=None,
			tied_with_best=True
		))

	# 3. Rank by mean passage recall, then mean chunk nDCG, then mean doc hit. The sort is stable, so equal scores
	# keep the setup order
	ranked_setup_scores = sorted(
		setup_scores,
		key=lambda setup_score: (setup_score.mean_passage_recall, setup_score.mean_chunk_ndcg, setup_score.mean_doc_hit),
		reverse=True
	)

	# 4. Paired bootstrap of every setup against the best one on passage recall. Every comparison uses the same draws:
	# resample_counts holds, for each resample, how often each question was drawn
	if len(ranked_setup_scores) > 1:
		question_count = len(question_ids)
		random_generator = numpy.random.default_rng(constants.BOOTSTRAP_SEED)
		resample_counts = random_generator.multinomial(
			question_count,
			numpy.full(question_count, 1.0 / question_count),
			size=constants.PAIRED_TEST_RESAMPLES
		).astype(float)

		best_recall = recall_by_setup_hash[ranked_setup_scores[0].setup.setup_hash]
		raw_p_values = []
		for setup_score in ranked_setup_scores[1:]:
			recall = recall_by_setup_hash[setup_score.setup.setup_hash]
			differences = numpy.zeros(question_count)
			shared = numpy.zeros(question_count)
			for position in range(question_count):
				question_id = question_ids[position]
				# Only the questions both setups have are paired
				if question_id in best_recall and question_id in recall:
					differences[position] = best_recall[question_id] - recall[question_id]
					shared[position] = 1.0

			difference_sums = resample_counts @ differences
			shared_counts = resample_counts @ shared
			mean_differences = numpy.zeros(constants.PAIRED_TEST_RESAMPLES)
			numpy.divide(difference_sums, shared_counts, out=mean_differences, where=shared_counts > 0)

			# Two-sided p-value. The tolerance keeps rounding noise around 0 counted as 0
			at_most_zero = (numpy.count_nonzero(mean_differences <= 1e-12) + 1) / (constants.PAIRED_TEST_RESAMPLES + 1)
			at_least_zero = (numpy.count_nonzero(mean_differences >= -1e-12) + 1) / (constants.PAIRED_TEST_RESAMPLES + 1)
			raw_p_values.append(min(1.0, 2.0 * min(at_most_zero, at_least_zero)))

		# Holm correction: from the smallest p-value up, each is multiplied by the comparisons not yet passed
		comparison_count = len(raw_p_values)
		order = numpy.argsort(raw_p_values, kind="stable")
		corrected_p_value = 0.0
		for step in range(comparison_count):
			position = int(order[step])
			corrected_p_value = max(corrected_p_value, min(1.0, (comparison_count - step) * raw_p_values[position]))
			setup_score = ranked_setup_scores[position + 1]
			setup_score.p_value = corrected_p_value
			setup_score.tied_with_best = corrected_p_value >= constants.SIGNIFICANCE_LEVEL

	tied_setup_hashes = []
	for setup_score in ranked_setup_scores[1:]:
		if setup_score.tied_with_best:
			tied_setup_hashes.append(setup_score.setup.setup_hash)

	# 5. The 95% confidence interval of each mean, for the setups that are kept or tied with the best
	intervals_by_setup_hash = {}
	for rank in range(len(ranked_setup_scores)):
		setup_score = ranked_setup_scores[rank]
		if rank >= n_top_setups and not setup_score.tied_with_best:
			continue
		setup_hash = setup_score.setup.setup_hash
		intervals = {}
		for metric_name in metric_names:
			metric_values = numpy.array(values_by_setup_hash[setup_hash][metric_name], dtype=float)
			intervals[metric_name] = None
			if len(metric_values) > 0:
				random_generator = numpy.random.default_rng(constants.BOOTSTRAP_SEED)
				drawn = random_generator.integers(0, len(metric_values), size=(constants.CONFIDENCE_INTERVAL_RESAMPLES, len(metric_values)))
				resampled_means = metric_values[drawn].mean(axis=1)
				intervals[metric_name] = [
					float(numpy.percentile(resampled_means, 2.5)),
					float(numpy.percentile(resampled_means, 97.5))
				]
		intervals_by_setup_hash[setup_hash] = intervals

	# 6. Print the ranking, the top n_top_setups and then the setups tied with the best
	print(f"Setups ranked : {len(ranked_setup_scores)}, kept : {min(n_top_setups, len(ranked_setup_scores))}")
	top_setup_scores = ranked_setup_scores[:n_top_setups]
	for rank in range(len(top_setup_scores)):
		setup_score = top_setup_scores[rank]
		interval = intervals_by_setup_hash[setup_score.setup.setup_hash]["passage_recall"]
		print(
			f"{rank + 1}. {setup_score.setup.setup_hash} : "
			f"passage recall {setup_score.mean_passage_recall:.4f} [{interval[0]:.4f}, {interval[1]:.4f}] | "
			f"chunk hit {setup_score.mean_chunk_hit:.4f}, precision {setup_score.mean_chunk_precision:.4f}, "
			f"mrr {setup_score.mean_chunk_mrr:.4f}, ndcg {setup_score.mean_chunk_ndcg:.4f}, "
			f"first_relevant_rank {setup_score.mean_chunk_first_relevant_rank} | "
			f"doc hit {setup_score.mean_doc_hit:.4f}, precision {setup_score.mean_doc_precision:.4f}, "
			f"recall {setup_score.mean_doc_recall:.4f}, mrr {setup_score.mean_doc_mrr:.4f}, "
			f"ndcg {setup_score.mean_doc_ndcg:.4f}, first_relevant_rank {setup_score.mean_doc_first_relevant_rank} "
			f"over {setup_score.queries_count} queries"
		)
	print(f"Setups tied with the best : {len(tied_setup_hashes)}")
	for setup_score in ranked_setup_scores[1:]:
		if not setup_score.tied_with_best:
			continue
		interval = intervals_by_setup_hash[setup_score.setup.setup_hash]["passage_recall"]
		print(
			f"Tied {setup_score.setup.setup_hash} : passage recall {setup_score.mean_passage_recall:.4f} "
			f"[{interval[0]:.4f}, {interval[1]:.4f}], corrected p-value {setup_score.p_value:.4f}"
		)

	# 7. Save each top setup to its own file, through a temporary file
	setup_path = paths.get_setup_path(output_path, dataset_name)
	os.makedirs(setup_path, exist_ok=True)
	best_setup_paths = []
	for rank in range(len(top_setup_scores)):
		setup_score = top_setup_scores[rank]

		setup_dict = dataclasses.asdict(setup_score.setup)
		del setup_dict["retrieved_eval"]
		del setup_dict["question_id"]

		saved_dict = {}
		saved_dict["dataset_name"] = dataset_name
		saved_dict["rank"] = rank + 1
		saved_dict["queries_count"] = setup_score.queries_count
		saved_dict["mean_chunk_hit"] = setup_score.mean_chunk_hit
		saved_dict["mean_chunk_precision"] = setup_score.mean_chunk_precision
		saved_dict["mean_passage_recall"] = setup_score.mean_passage_recall
		saved_dict["mean_chunk_mrr"] = setup_score.mean_chunk_mrr
		saved_dict["mean_chunk_ndcg"] = setup_score.mean_chunk_ndcg
		saved_dict["mean_chunk_first_relevant_rank"] = setup_score.mean_chunk_first_relevant_rank
		saved_dict["mean_doc_hit"] = setup_score.mean_doc_hit
		saved_dict["mean_doc_precision"] = setup_score.mean_doc_precision
		saved_dict["mean_doc_recall"] = setup_score.mean_doc_recall
		saved_dict["mean_doc_mrr"] = setup_score.mean_doc_mrr
		saved_dict["mean_doc_ndcg"] = setup_score.mean_doc_ndcg
		saved_dict["mean_doc_first_relevant_rank"] = setup_score.mean_doc_first_relevant_rank
		saved_dict["confidence_intervals"] = intervals_by_setup_hash[setup_score.setup.setup_hash]
		saved_dict["p_value_against_best"] = setup_score.p_value
		saved_dict["tied_with_best"] = setup_score.tied_with_best
		saved_dict["tied_setup_hashes"] = tied_setup_hashes
		saved_dict["setup"] = setup_dict

		setup_file_path = paths.get_setup_file_path(setup_path, setup_score.setup.setup_hash)
		with open(setup_file_path + ".tmp", "w", encoding="utf-8") as f:
			json.dump(saved_dict, f, indent=2)
		os.replace(setup_file_path + ".tmp", setup_file_path)
		print(f"Setup saved : {setup_file_path}")

		best_setup_paths.append(setup_file_path)

	# 8. The paths of the top setups' files, best first
	return best_setup_paths
