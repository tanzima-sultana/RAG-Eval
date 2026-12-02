import dataclasses


@dataclasses.dataclass
class Answer:
	# The id of the question the answer is for
	question_id: str
	# The answer the LLM wrote
	answer_texts: str
	# The LiteLLM model string of the LLM that wrote it
	llm_model: str
	# The tokens of the call that made it. Both are 0 when the reply was read from the LLM cache
	input_tokens: int
	output_tokens: int
