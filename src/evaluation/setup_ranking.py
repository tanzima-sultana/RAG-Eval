import dataclasses
import json
import os

from common import paths
from schema.setup import Setup
from schema.setup import SetupScore


def rank_setups(setups: list[Setup], n_top_setups: int, output_path: str, dataset_name: str) -> list[str]:
	"""
	Input: setups; n_top_setups; output_path; dataset_name.
	Output: the file paths of the best setups, best first.
	What it does: ranks the setups by mean chunk recall, then mean doc recall, then mean chunk MRR, and saves the top ones.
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

	# 2. The mean of each score over the entries of each setup
	setup_scores = []
	for setup_hash in setup_hashes:
		grouped_setups = setups_by_hash[setup_hash]
		chunk_hit_sum = 0.0
		chunk_precision_sum = 0.0
		chunk_recall_sum = 0.0
		chunk_mrr_sum = 0.0
		chunk_ndcg_sum = 0.0
		chunk_first_relevant_rank_sum = 0.0
		doc_hit_sum = 0.0
		doc_precision_sum = 0.0
		doc_recall_sum = 0.0
		doc_mrr_sum = 0.0
		doc_ndcg_sum = 0.0
		doc_first_relevant_rank_sum = 0.0
		for grouped_setup in grouped_setups:
			chunk_level = grouped_setup.retrieved_eval.chunk_level
			chunk_hit_sum = chunk_hit_sum + chunk_level.hit
			chunk_precision_sum = chunk_precision_sum + chunk_level.precision
			chunk_recall_sum = chunk_recall_sum + chunk_level.recall
			chunk_mrr_sum = chunk_mrr_sum + chunk_level.mrr
			chunk_ndcg_sum = chunk_ndcg_sum + chunk_level.ndcg
			chunk_first_relevant_rank_sum = chunk_first_relevant_rank_sum + chunk_level.first_relevant_rank

			doc_level = grouped_setup.retrieved_eval.doc_level
			doc_hit_sum = doc_hit_sum + doc_level.hit
			doc_precision_sum = doc_precision_sum + doc_level.precision
			doc_recall_sum = doc_recall_sum + doc_level.recall
			doc_mrr_sum = doc_mrr_sum + doc_level.mrr
			doc_ndcg_sum = doc_ndcg_sum + doc_level.ndcg
			doc_first_relevant_rank_sum = doc_first_relevant_rank_sum + doc_level.first_relevant_rank
		queries_count = len(grouped_setups)
		setup_scores.append(SetupScore(
			setup=grouped_setups[0],
			queries_count=queries_count,
			mean_chunk_hit=chunk_hit_sum / queries_count,
			mean_chunk_precision=chunk_precision_sum / queries_count,
			mean_chunk_recall=chunk_recall_sum / queries_count,
			mean_chunk_mrr=chunk_mrr_sum / queries_count,
			mean_chunk_ndcg=chunk_ndcg_sum / queries_count,
			mean_chunk_first_relevant_rank=chunk_first_relevant_rank_sum / queries_count,
			mean_doc_hit=doc_hit_sum / queries_count,
			mean_doc_precision=doc_precision_sum / queries_count,
			mean_doc_recall=doc_recall_sum / queries_count,
			mean_doc_mrr=doc_mrr_sum / queries_count,
			mean_doc_ndcg=doc_ndcg_sum / queries_count,
			mean_doc_first_relevant_rank=doc_first_relevant_rank_sum / queries_count
		))

	# 3. Rank by mean chunk recall, then mean doc recall, then mean chunk MRR. The sort is stable, so equal scores keep the setup order
	ranked_setup_scores = sorted(
		setup_scores,
		key=lambda setup_score: (setup_score.mean_chunk_recall, setup_score.mean_doc_recall, setup_score.mean_chunk_mrr),
		reverse=True
	)

	# 4. Print the ranking and keep the top n_top_setups
	print(f"Setups ranked : {len(ranked_setup_scores)}, kept : {min(n_top_setups, len(ranked_setup_scores))}")
	top_setup_scores = ranked_setup_scores[:n_top_setups]
	for rank in range(len(top_setup_scores)):
		setup_score = top_setup_scores[rank]
		print(
			f"{rank + 1}. {setup_score.setup.setup_hash} : "
			f"chunk hit {setup_score.mean_chunk_hit:.4f}, precision {setup_score.mean_chunk_precision:.4f}, "
			f"recall {setup_score.mean_chunk_recall:.4f}, mrr {setup_score.mean_chunk_mrr:.4f}, "
			f"ndcg {setup_score.mean_chunk_ndcg:.4f}, first_relevant_rank {setup_score.mean_chunk_first_relevant_rank:.4f} | "
			f"doc hit {setup_score.mean_doc_hit:.4f}, precision {setup_score.mean_doc_precision:.4f}, "
			f"recall {setup_score.mean_doc_recall:.4f}, mrr {setup_score.mean_doc_mrr:.4f}, "
			f"ndcg {setup_score.mean_doc_ndcg:.4f}, first_relevant_rank {setup_score.mean_doc_first_relevant_rank:.4f} "
			f"over {setup_score.queries_count} queries"
		)

	# 5. Save each top setup to its own file, through a temporary file
	setup_path = paths.get_setup_path(output_path, dataset_name)
	os.makedirs(setup_path, exist_ok=True)
	best_setup_paths = []
	for rank in range(len(top_setup_scores)):
		setup_score = top_setup_scores[rank]

		setup_dict = dataclasses.asdict(setup_score.setup)
		del setup_dict["retrieved_eval"]

		saved_dict = {}
		saved_dict["dataset_name"] = dataset_name
		saved_dict["rank"] = rank + 1
		saved_dict["queries_count"] = setup_score.queries_count
		saved_dict["mean_chunk_hit"] = setup_score.mean_chunk_hit
		saved_dict["mean_chunk_precision"] = setup_score.mean_chunk_precision
		saved_dict["mean_chunk_recall"] = setup_score.mean_chunk_recall
		saved_dict["mean_chunk_mrr"] = setup_score.mean_chunk_mrr
		saved_dict["mean_chunk_ndcg"] = setup_score.mean_chunk_ndcg
		saved_dict["mean_chunk_first_relevant_rank"] = setup_score.mean_chunk_first_relevant_rank
		saved_dict["mean_doc_hit"] = setup_score.mean_doc_hit
		saved_dict["mean_doc_precision"] = setup_score.mean_doc_precision
		saved_dict["mean_doc_recall"] = setup_score.mean_doc_recall
		saved_dict["mean_doc_mrr"] = setup_score.mean_doc_mrr
		saved_dict["mean_doc_ndcg"] = setup_score.mean_doc_ndcg
		saved_dict["mean_doc_first_relevant_rank"] = setup_score.mean_doc_first_relevant_rank
		saved_dict["setup"] = setup_dict

		setup_file_path = paths.get_setup_file_path(setup_path, setup_score.setup.setup_hash)
		with open(setup_file_path + ".tmp", "w", encoding="utf-8") as f:
			json.dump(saved_dict, f, indent=2)
		os.replace(setup_file_path + ".tmp", setup_file_path)
		print(f"Setup saved : {setup_file_path}")

		best_setup_paths.append(setup_file_path)

	# 6. The paths of the top setups' files, best first
	return best_setup_paths
