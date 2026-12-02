import dataclasses


@dataclasses.dataclass
class AnswerEval:
	# The id of the eval sample whose answer was judged
	question_id: str
	# Metric name to score, from 0 to 1, in the order of the metrics: correctness, faithfulness and relevance
	scores: dict[str, float]
