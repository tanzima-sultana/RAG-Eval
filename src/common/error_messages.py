import enum


# The dev message of a question that was answered. It is not an error, and the client is shown no message for it
PIPELINE_SUCCESS_DEV_MESSAGE = "Pipeline: successful."

# Added to the dev message of an answered question whose evaluation failed
ANSWER_EVAL_FAILED_DEV_MESSAGE = "Answer eval: failed."

# The one client message of every startup error
SERVICE_UNAVAILABLE_MESSAGE = "The service is currently unavailable. Please try again later."


class PipelineError(enum.Enum):
	# Every error of the pipeline, each as (client message, dev message). Two members must never have both texts the
	# same, since Enum would treat the second as another name of the first

	# Errors while a question is answered
	QUERY_EMPTY = ("Please enter a question.", "Query: question or question id is empty.")
	QUERY_FAILED = ("Your question couldn't be processed. Please try again.", "Query: step failed.")
	NOTHING_RETRIEVED = ("No relevant information was found. Please try rephrasing your question.", "Retrieval: nothing retrieved.")
	RETRIEVAL_FAILED = ("The search couldn't be completed. Please try again.", "Retrieval: step failed.")
	CONTEXT_FAILED = ("The answer couldn't be prepared. Please try again.", "Context: step failed.")
	PROMPT_FAILED = ("The answer couldn't be prepared. Please try again.", "Prompt: step failed.")
	ANSWER_FAILED = ("An answer couldn't be generated. Please try again.", "Answer: step failed.")
	UNEXPECTED_FAILED = ("Something went wrong. Please try again.", "Pipeline: unexpected error.")

	# Errors while the pipeline is built
	STARTUP_CONFIG = (SERVICE_UNAVAILABLE_MESSAGE, "Startup: pipeline config is missing or invalid.")
	STARTUP_BEST_SETUP = (SERVICE_UNAVAILABLE_MESSAGE, "Startup: best setup file is missing or invalid.")
	STARTUP_CHUNKS = (SERVICE_UNAVAILABLE_MESSAGE, "Startup: chunks are missing or unreadable.")
	STARTUP_EMBEDDING_MODEL = (SERVICE_UNAVAILABLE_MESSAGE, "Startup: embedding model failed to load.")
	STARTUP_BM25_INDEX = (SERVICE_UNAVAILABLE_MESSAGE, "Startup: BM25 index failed to load.")
	STARTUP_DENSE_INDEX = (SERVICE_UNAVAILABLE_MESSAGE, "Startup: FAISS index or Qdrant collection failed to load.")
	STARTUP_DENSE_INDEX_TYPE = (SERVICE_UNAVAILABLE_MESSAGE, "Startup: dense index type is unknown.")
	STARTUP_QUERY_RETRIEVAL = (SERVICE_UNAVAILABLE_MESSAGE, "Startup: query or retrieval settings are invalid, or the reranker failed to load.")
	STARTUP_LLM = (SERVICE_UNAVAILABLE_MESSAGE, "Startup: LLM settings are invalid, or a paid model was used without ALLOW_PAID_API=1.")
	STARTUP_UNEXPECTED = (SERVICE_UNAVAILABLE_MESSAGE, "Startup: unexpected error.")

	def __init__(self, message: str, dev_msg: str):
		"""
		Input: message, the text shown to the client; dev_msg, the text for the developer.
		Output: nothing.
		What it does: gives each member its two texts as attributes.
		"""
		self.message = message
		self.dev_msg = dev_msg
