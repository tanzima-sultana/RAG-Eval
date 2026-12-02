import dataclasses


@dataclasses.dataclass
class Prompt:
	# The id of the question the prompt was built for
	question_id: str
	# The instructions the LLM follows, the same for every question
	system_prompt: str
	# The context and the question
	user_prompt: str
