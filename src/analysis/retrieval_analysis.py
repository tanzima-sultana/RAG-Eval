import os

from schema.setup import Setup


# What each retrieval metric means, printed once above the numbers
METRIC_MEANINGS = [
	("hit", "share of queries with at least one relevant chunk among the retrieved chunks"),
	("precision", "share of the retrieved chunks that are relevant"),
	("recall", "share of the context passages that were found"),
	("mrr", "mean of 1 / the rank of the first relevant chunk, so higher means it is nearer the top"),
	("ndcg", "how near the top the relevant chunks are, from 0 to 1"),
]


class RetrievalAnalysis:
	def analyze(self, setups: list[Setup], best_setup_paths: list[str]) -> None:
		"""
		Input: setups, one Setup entry per retrieved query, each holding the scores of that query; best_setup_paths, the
		files of the best setups, best first, each named by its setup hash.
		Output: nothing.
		What it does: prints what each metric means, the mean scores over all entries, the mean scores for each query type,
		reranking value and dense index type, a row of mean scores for every setup, best first, and the rows of the best
		setups again, set under the overall means.
		"""
		print("\n\nRetrieval analysis")
		if len(setups) == 0:
			print("No retrieved queries to analyze.")
			return

		# 1. What the metrics mean
		print("\nMetrics, each a mean over the retrieved queries, from 0 to 1:")
		for metric_name, metric_meaning in METRIC_MEANINGS:
			print(f"  {metric_name} : {metric_meaning}")

		# 2. The means over all entries
		overall_means = self.means(setups)
		print(f"\nOverall : {len(setups)} retrieved queries")
		print(self.format_means(overall_means))

		# 3. The means for each choice, one choice at a time
		query_type_labels = []
		reranking_labels = []
		dense_index_labels = []
		for setup in setups:
			query_type_labels.append(setup.query_args.query_type)
			reranking_labels.append(self.reranking_label(setup))
			dense_index_labels.append(self.dense_index_label(setup))
		self.print_means_by_label("Query type", setups, query_type_labels)
		self.print_means_by_label("Reranking", setups, reranking_labels)
		self.print_means_by_label("Dense index", setups, dense_index_labels)

		# 4. Group the entries by setup hash, in the order they first appear, and rank the groups by mean recall and then
		# mean MRR, as the setup ranking does
		setup_hashes = []
		entries_by_setup_hash = {}
		for setup in setups:
			if setup.setup_hash not in entries_by_setup_hash:
				setup_hashes.append(setup.setup_hash)
				entries_by_setup_hash[setup.setup_hash] = []
			entries_by_setup_hash[setup.setup_hash].append(setup)

		setup_rows = []
		for setup_hash in setup_hashes:
			entries = entries_by_setup_hash[setup_hash]
			setup_rows.append((setup_hash, entries, self.means(entries)))
		ranked_setup_rows = sorted(setup_rows, key=lambda setup_row: (setup_row[2][2], setup_row[2][3]), reverse=True)

		best_setup_hashes = []
		for best_setup_path in best_setup_paths:
			best_setup_hashes.append(os.path.splitext(os.path.basename(best_setup_path))[0])

		# 5. A row for every setup, best first
		print(f"\nAll setups : {len(ranked_setup_rows)}, ranked by mean recall and then mean MRR. The best ones are marked")
		print(self.row_header())
		for rank_index in range(len(ranked_setup_rows)):
			setup_hash, entries, setup_means = ranked_setup_rows[rank_index]
			mark = ""
			if setup_hash in best_setup_hashes:
				mark = "best"
			print(self.format_row(rank_index + 1, mark, entries[0], len(entries), setup_means))

		# 6. The best setups, under the overall means
		print(f"\nBest setups : {len(best_setup_hashes)}, kept by the setup ranking")
		print(self.row_header())
		print(f"{'':>5} {'':<5} {'overall':<12} {'':<9} {'':<12} {'':<42} {'':<14} {len(setups):>7} {self.format_means(overall_means, with_labels=False)}")
		for rank_index in range(len(ranked_setup_rows)):
			setup_hash, entries, setup_means = ranked_setup_rows[rank_index]
			if setup_hash in best_setup_hashes:
				print(self.format_row(rank_index + 1, "best", entries[0], len(entries), setup_means))

	def means(self, setups: list[Setup]) -> tuple[float, float, float, float, float]:
		"""
		Input: setups, a non empty list of Setup entries.
		Output: the mean hit, precision, recall, MRR and nDCG of their retrieved evals.
		What it does: adds each score over the entries and divides by their number.
		"""
		hit_sum = 0.0
		precision_sum = 0.0
		recall_sum = 0.0
		mrr_sum = 0.0
		ndcg_sum = 0.0
		for setup in setups:
			hit_sum = hit_sum + setup.retrieved_eval.hit
			precision_sum = precision_sum + setup.retrieved_eval.precision
			recall_sum = recall_sum + setup.retrieved_eval.recall
			mrr_sum = mrr_sum + setup.retrieved_eval.mrr
			ndcg_sum = ndcg_sum + setup.retrieved_eval.ndcg
		count = len(setups)
		return hit_sum / count, precision_sum / count, recall_sum / count, mrr_sum / count, ndcg_sum / count

	def format_means(self, means: tuple[float, float, float, float, float], with_labels: bool = True) -> str:
		"""
		Input: means, the five mean scores; with_labels, True to write the name of each score.
		Output: one line with the five scores to four decimals.
		What it does: formats the scores, with their names or only their numbers.
		"""
		if with_labels:
			return (
				f"  hit {means[0]:.4f}, precision {means[1]:.4f}, recall {means[2]:.4f}, "
				f"mrr {means[3]:.4f}, ndcg {means[4]:.4f}"
			)
		return f"{means[0]:>7.4f} {means[1]:>9.4f} {means[2]:>7.4f} {means[3]:>7.4f} {means[4]:>7.4f}"

	def reranking_label(self, setup: Setup) -> str:
		"""
		Input: setup, one Setup entry.
		Output: "reranking on" or "reranking off".
		What it does: names the reranking value of the entry in words.
		"""
		if setup.retrieval_args.reranking:
			return "reranking on"
		return "reranking off"

	def dense_index_label(self, setup: Setup) -> str:
		"""
		Input: setup, one Setup entry.
		Output: the FAISS type of the entry, or "vectordb".
		What it does: names the dense index of the entry in words.
		"""
		if setup.dense_index_type == "FAISS":
			return setup.faiss_args.faiss_type
		return "vectordb"

	def print_means_by_label(self, title: str, setups: list[Setup], labels: list[str]) -> None:
		"""
		Input: title, the name of the choice; setups, the Setup entries; labels, the label of each entry for that choice,
		in the same order.
		Output: nothing.
		What it does: groups the entries by label, in the order the labels first appear, and prints the number of entries
		and the mean scores of each group.
		"""
		label_order = []
		entries_by_label = {}
		for setup_index in range(len(setups)):
			label = labels[setup_index]
			if label not in entries_by_label:
				label_order.append(label)
				entries_by_label[label] = []
			entries_by_label[label].append(setups[setup_index])

		print(f"\n{title} :")
		for label in label_order:
			entries = entries_by_label[label]
			print(f"  {label} ({len(entries)} retrieved queries)")
			print("  " + self.format_means(self.means(entries)))

	def row_header(self) -> str:
		"""
		Input: none.
		Output: the header line of the setup rows.
		What it does: names each column of a setup row.
		"""
		return (
			f"{'rank':>5} {'':<5} {'query type':<12} {'reranking':<9} {'dense index':<12} {'embedder':<42} "
			f"{'build':<14} {'queries':>7} {'hit':>7} {'precision':>9} {'recall':>7} {'mrr':>7} {'ndcg':>7}"
		)

	def format_row(
		self,
		rank: int,
		mark: str,
		setup: Setup,
		queries_count: int,
		means: tuple[float, float, float, float, float]
	) -> str:
		"""
		Input: rank; mark, "best" or ""; setup, one entry of the setup; queries_count, its number of retrieved queries;
		means, its five mean scores.
		Output: one line for the setup.
		What it does: writes the rank, the settings in words, the build hash as a small reference, the number of queries
		and the five means in the columns of row_header.
		"""
		reranking_text = "on"
		if not setup.retrieval_args.reranking:
			reranking_text = "off"
		return (
			f"{rank:>5} {mark:<5} {setup.query_args.query_type:<12} {reranking_text:<9} {self.dense_index_label(setup):<12} "
			f"{setup.embedder_args.model_name:<42} {setup.build_hash:<14} {queries_count:>7} "
			f"{self.format_means(means, with_labels=False)}"
		)
