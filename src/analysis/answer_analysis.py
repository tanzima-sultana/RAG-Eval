from schema.answer_eval import AnswerEval


# What each answer metric means, printed once above the numbers. A metric not listed here is printed without a meaning
ANSWER_METRIC_MEANINGS = {
	"correctness": "how well the answer matches the reference answer",
	"faithfulness": "how much of the answer the retrieved context supports",
	"relevance": "how well the answer addresses the question",
}


class AnswerAnalysis:
	def analyze(self, answer_evals: list[AnswerEval], seconds_by_eval_sample_id: dict[str, float]) -> None:
		"""
		Input: answer_evals, one AnswerEval per answered question; seconds_by_eval_sample_id, the seconds each question
		took to answer, by eval sample id.
		Output: nothing.
		What it does: prints what each metric means, then for each metric the mean, the lowest and the highest score with
		the question id of the lowest and the highest, then the mean, the slowest and the total time of a question with
		the id of the slowest.
		"""
		print("\n\nAnswer analysis")
		if len(answer_evals) == 0:
			print("No answers to analyze.")
			return

		# 1. The metrics, in the order of the first answer
		metric_names = list(answer_evals[0].scores.keys())
		print("\nMetrics, each from 0 to 1:")
		for metric_name in metric_names:
			metric_meaning = ANSWER_METRIC_MEANINGS.get(metric_name)
			if metric_meaning is None:
				print(f"  {metric_name}")
			else:
				print(f"  {metric_name} : {metric_meaning}")

		# 2. The mean, lowest and highest score of each metric
		print(f"\nScores over {len(answer_evals)} answers:")
		for metric_name in metric_names:
			score_sum = 0.0
			lowest_score = None
			lowest_question_id = ""
			highest_score = None
			highest_question_id = ""
			for answer_eval in answer_evals:
				score = answer_eval.scores[metric_name]
				score_sum = score_sum + score
				if lowest_score is None or score < lowest_score:
					lowest_score = score
					lowest_question_id = answer_eval.question_id
				if highest_score is None or score > highest_score:
					highest_score = score
					highest_question_id = answer_eval.question_id
			mean_score = score_sum / len(answer_evals)
			print(
				f"  {metric_name} : mean {mean_score:.4f}, lowest {lowest_score:.4f} ({lowest_question_id}), "
				f"highest {highest_score:.4f} ({highest_question_id})"
			)

		# 3. The time of a question
		if len(seconds_by_eval_sample_id) == 0:
			return
		total_seconds = 0.0
		slowest_seconds = None
		slowest_question_id = ""
		for question_id in seconds_by_eval_sample_id:
			seconds = seconds_by_eval_sample_id[question_id]
			total_seconds = total_seconds + seconds
			if slowest_seconds is None or seconds > slowest_seconds:
				slowest_seconds = seconds
				slowest_question_id = question_id
		mean_seconds = total_seconds / len(seconds_by_eval_sample_id)
		print(f"\nTime to answer a question over {len(seconds_by_eval_sample_id)} questions:")
		print(f"  mean {mean_seconds:.2f} s, slowest {slowest_seconds:.2f} s ({slowest_question_id}), total {total_seconds:.2f} s")
