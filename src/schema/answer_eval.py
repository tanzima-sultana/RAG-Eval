import dataclasses


@dataclasses.dataclass
class AnswerEval:
	question_id: str
	scores: dict[str, float]
