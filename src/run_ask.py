import time
import uuid

from common.args import parse_ask_config
from rag.serving.pipeline import Pipeline
from schema.response import Response


def run_ask(args) -> Response:
	"""
	Input: args, the parsed ask config with the question.
	Output: the pipeline's Response.
	What it does: answers the question with the best setup and prints every field of the Response, one labelled line
	each, except the retrieved context texts. The cache setting comes from the pipeline config.
	"""
	# 1. A new random id for this question
	question_id = str(uuid.uuid4())

	# 2. Answer the question with the best setup
	print(f"Setup : {args.setup_path}")
	pipeline = Pipeline(args.pipeline_config_path, args.setup_path)
	response = pipeline.invoke(question_id, args.question, run_answer_eval=args.run_answer_eval)

	# 3. Print the response, one labelled line per field
	print(f"Question id : {question_id}")
	print(f"Question : {response.question}")
	print(f"Answer : {response.answer.answer_texts}")
	for citation in response.citations:
		print(f"Citation : [{citation.number}] {citation.source}, pages {citation.page_numbers}, chunk {citation.chunk_id}")
	print(f"Status : {response.status}")
	print(f"Latency : {response.latency}")
	print(f"Query model : {response.query_model}")
	print(f"Answer model : {response.answer_model}")
	print(f"Answer eval model : {response.answer_eval_model}")
	print(f"Answer eval : {response.answer_eval.scores}")
	print(f"Answer eval latency : {response.answer_eval_latency}")
	print(f"Cost USD : {response.cost_usd}")
	return response


if __name__ == "__main__":
	print("\n ------------- Ask -------- \n")
	start = time.time()

	"""
	Input: --config, --question and any override flags from the command line.
	Output: nothing.
	What it does: parses the ask config and the question, and answers it.
	"""
	args = parse_ask_config()
	run_ask(args)

	elapsed_time = time.time() - start
	print("\n\nElapsed time : ", elapsed_time)
