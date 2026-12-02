import dataclasses


@dataclasses.dataclass
class Context:
	# The id of the question the context was built for
	question_id: str
	# The ids of the chunks in the context, in the order they were placed
	chunk_ids: list[str]
	# The final text: the chunk texts in that order, one blank line between them
	context_texts: str
