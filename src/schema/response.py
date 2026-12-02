import dataclasses

from schema.answer import Answer
from schema.answer_eval import AnswerEval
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
	# One LLM of one question: query, answer or judge. The name is "" and the numbers are 0 if it was not used
	# The LiteLLM model string
	llm_model: str
	# The tokens and cost of its calls, 0 when the replies were read from the LLM cache
	input_tokens: int
	output_tokens: int
	cost_usd: float
	# True when the step needed a reply of this LLM and made no real call
	cache_hit: bool


@dataclasses.dataclass
class Response:
	latency: Latency

	question: str
	query_model: Model

	answer: Answer
	answer_model: Model
	citations: list[Citation]
	retrieved_context_texts: list[str]

	# The total cost of the question in US dollars: the query and answer LLMs, without the eval
	cost_usd: float

	answer_eval_model: Model
	answer_eval: AnswerEval
	answer_eval_latency: float

	status: Status
