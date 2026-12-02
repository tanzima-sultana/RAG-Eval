import dataclasses

from schema.citation import Citation


@dataclasses.dataclass
class Response:
	# What the pipeline gives back for one question
	# The id of the question
	question_id: str
	# The answer text, with the [n] markers the LLM wrote
	answer_texts: str
	# The sources of the markers in the answer, in the order they first appear
	citations: list[Citation]
	# The texts of the chunks the answer was made from
	retrieved_context_texts: list[str]
