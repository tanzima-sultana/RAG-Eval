import dataclasses

from schema.citation import Citation


@dataclasses.dataclass
class Latency:
	# The seconds one question took in the pipeline. A step that was not reached is 0.0
	# The whole question
	total_seconds: float
	# Making the queries
	query_seconds: float
	# Retrieving every query and joining their chunks
	retrieval_seconds: float
	# Building the context
	context_seconds: float
	# Building the prompt
	prompt_seconds: float
	# Generating the answer
	answer_seconds: float


@dataclasses.dataclass
class Status:
	# How one question ended
	# "successful" or "failed"
	state: str
	# The text shown to the client, "" for a successful question
	message: str
	# The text for the developer, with the error's type and text if an error was raised
	dev_msg: str


@dataclasses.dataclass
class Model:
	# The answer LLM of one question. The name is "" and the tokens are 0 if the answer step did not finish
	# The LiteLLM model string
	llm_model: str
	# The tokens of the call. Both are 0 when the reply was read from the LLM cache
	input_tokens: int
	output_tokens: int


@dataclasses.dataclass
class Response:
	# What the pipeline gives back for one question
	# The time of the question and of each step
	latency: Latency
	# The id of the question
	question_id: str
	# The answer text, with the [n] markers the LLM wrote
	answer_texts: str
	# The sources of the markers in the answer, in the order they first appear
	citations: list[Citation]
	# The texts of the chunks the answer was made from
	retrieved_context_texts: list[str]
	# How the question ended
	status: Status
	# The answer LLM and its tokens
	model: Model
