import dataclasses
import json
import os

from common import paths
from schema.setup import Setup
from schema.setup import SetupScore


def rank_setups(setups: list[Setup], n_top_setups: int, output_path: str, dataset_name: str) -> list[str]:
	"""
	Input: setups, one Setup per query, each holding the retrieved eval of that query; n_top_setups, the number of
	setups to keep; output_path, the root output folder; dataset_name.
	Output: the paths of the files of the best n_top_setups setups, best first.
	What it does: groups the entries by setup hash, takes the mean hit, recall, MRR and nDCG of each group over its
	entries, ranks the groups by mean recall and then mean MRR, prints the ranking, saves each top setup to its own file
	{output_path}/{dataset_name}/setup/{setup_hash}.json, through a temporary file, and returns the paths of those files.
	A file holds the dataset name, the setup without its per-query retrieved eval, its mean scores and its rank.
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
		hit_sum = 0.0
		recall_sum = 0.0
		mrr_sum = 0.0
		ndcg_sum = 0.0
		for grouped_setup in grouped_setups:
			hit_sum = hit_sum + grouped_setup.retrieved_eval.hit
			recall_sum = recall_sum + grouped_setup.retrieved_eval.recall
			mrr_sum = mrr_sum + grouped_setup.retrieved_eval.mrr
			ndcg_sum = ndcg_sum + grouped_setup.retrieved_eval.ndcg
		queries_count = len(grouped_setups)
		setup_scores.append(SetupScore(
			setup=grouped_setups[0],
			queries_count=queries_count,
			mean_hit=hit_sum / queries_count,
			mean_recall=recall_sum / queries_count,
			mean_mrr=mrr_sum / queries_count,
			mean_ndcg=ndcg_sum / queries_count
		))

	# 3. Rank by mean recall, then mean MRR. The sort is stable, so equal scores keep the setup order
	ranked_setup_scores = sorted(
		setup_scores,
		key=lambda setup_score: (setup_score.mean_recall, setup_score.mean_mrr),
		reverse=True
	)

	# 4. Print the ranking and keep the top n_top_setups
	print(f"Setups ranked : {len(ranked_setup_scores)}, kept : {min(n_top_setups, len(ranked_setup_scores))}")
	top_setup_scores = ranked_setup_scores[:n_top_setups]
	for rank in range(len(top_setup_scores)):
		setup_score = top_setup_scores[rank]
		print(
			f"{rank + 1}. {setup_score.setup.setup_hash} : recall {setup_score.mean_recall:.4f}, "
			f"mrr {setup_score.mean_mrr:.4f}, ndcg {setup_score.mean_ndcg:.4f}, hit {setup_score.mean_hit:.4f} "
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
		saved_dict["mean_hit"] = setup_score.mean_hit
		saved_dict["mean_recall"] = setup_score.mean_recall
		saved_dict["mean_mrr"] = setup_score.mean_mrr
		saved_dict["mean_ndcg"] = setup_score.mean_ndcg
		saved_dict["setup"] = setup_dict

		setup_file_path = paths.get_setup_file_path(setup_path, setup_score.setup.setup_hash)
		with open(setup_file_path + ".tmp", "w", encoding="utf-8") as f:
			json.dump(saved_dict, f, indent=2)
		os.replace(setup_file_path + ".tmp", setup_file_path)
		print(f"Setup saved : {setup_file_path}")

		best_setup_paths.append(setup_file_path)

	# 6. The paths of the top setups' files, best first
	return best_setup_paths
