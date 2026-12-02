import dataclasses


@dataclasses.dataclass
class Answer:
	question_id: str
	answer_texts: str
