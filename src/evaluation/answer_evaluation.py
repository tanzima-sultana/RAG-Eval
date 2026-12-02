import json
import os
import sqlite3

from langchain_community.cache import SQLiteCache
from langchain_core.load import loads
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration

from common.args import OllamaArgs
from llm_provider.llm_provider import LLMProvider
from schema.answer_eval import AnswerEval
from schema.eval_sample import EvalSample
from schema.llm import LLMArgs


# The judge prompts, one per metric. Each defines its measure and asks for only a JSON score from 0 to 1. To add a metric,
# add its prompt here and one entry to ANSWER_METRICS
CORRECTNESS_PROMPT = """You are a strict judge. Score how well the answer matches the reference answer.
1 means the answer states the same facts as the reference answer. 0 means it contradicts the reference answer or states none of its facts.
A score between 0 and 1 is the share of the reference answer's facts that the answer gets right.
Ignore wording and style. Do not use any knowledge from outside the reference answer.
Reply with only JSON, like {"score": 0.5}, where score is a number from 0 to 1."""

FAITHFULNESS_PROMPT = """You are a strict judge. Score how much of the answer the context supports.
1 means every statement in the answer is supported by the context. 0 means none of them is.
A score between 0 and 1 is the share of the answer's statements that the context supports.
Do not judge whether the answer is true outside the context. Do not use any knowledge from outside the context.
Reply with only JSON, like {"score": 0.5}, where score is a number from 0 to 1."""

RELEVANCE_PROMPT = """You are a strict judge. Score how well the answer addresses the question.
1 means the answer fully addresses what the question asks. 0 means it is unrelated to the question or does not address it.
Do not judge whether the answer is correct.
Reply with only JSON, like {"score": 0.5}, where score is a number from 0 to 1."""

# The metrics, in the order they are judged: (metric name, its system prompt)
ANSWER_METRICS = [
	("correctness", CORRECTNESS_PROMPT),
	("faithfulness", FAITHFULNESS_PROMPT),
	("relevance", RELEVANCE_PROMPT),
]

# Input: {question}, {reference_answer}, {context}, {answer}. The same for every metric
JUDGE_USER_PROMPT = """Question: {question}

Reference answer: {reference_answer}

Context:
{context}

Answer: {answer}"""


# The metrics of a live question, which has no reference answer
LIVE_ANSWER_METRICS = [
	("faithfulness", FAITHFULNESS_PROMPT),
	("relevance", RELEVANCE_PROMPT),
]

# Input: {question}, {context}, {answer}. The same for every live metric
LIVE_JUDGE_USER_PROMPT = """Question: {question}

Context:
{context}

Answer: {answer}"""


class AnswerEvalLLMCache(SQLiteCache):
	def __init__(self, database_path: str, settings_key: str):
		"""
		Input: database_path, the SQLite file the judge LLM's replies are saved in; settings_key, the judge LLM settings
		LangChain leaves out of its cache key (max_tokens, the Ollama context length and the Ollama URL), as one string.
		Output: nothing.
		What it does: opens the LangChain SQLite LLM cache on the file, creating its table if needed, and stores the
		file path and settings_key. Each reply is saved under (prompt, LangChain's llm string + settings_key).
		"""
		super().__init__(database_path=database_path)
		self.database_path = database_path
		self.settings_key = settings_key

	def lookup(self, prompt: str, llm_string: str) -> list[ChatGeneration] | None:
		"""
		Input: prompt, the prompt LangChain sends to the judge LLM; llm_string, LangChain's string of the LLM settings.
		Output: the saved replies of this prompt and settings, or None if none is saved.
		What it does: reads the saved rows from the SQLite file and turns each back into a ChatGeneration with
		LangChain's loads, naming the allowed classes explicitly, so no warning is raised and future LangChain versions
		still read them.
		"""
		connection = sqlite3.connect(self.database_path)
		try:
			rows = connection.execute(
				"SELECT response FROM full_llm_cache WHERE prompt = ? AND llm = ? ORDER BY idx",
				(prompt, llm_string + self.settings_key)
			).fetchall()
		finally:
			connection.close()

		if len(rows) == 0:
			return None

		generations = []
		for row in rows:
			generations.append(loads(row[0], allowed_objects=[ChatGeneration, AIMessage]))
		return generations

	def update(self, prompt: str, llm_string: str, return_val: list[ChatGeneration]) -> None:
		"""
		Input: prompt, the prompt LangChain sent to the judge LLM; llm_string, LangChain's string of the LLM settings;
		return_val, the judge LLM's replies.
		Output: nothing.
		What it does: turns LiteLLM's Usage object in each reply's token_usage into a plain dict, on a copy of the
		reply, since LangChain cannot save it, and saves the replies under (prompt, llm_string + settings_key).
		"""
		cleaned_generations = []
		for generation in return_val:
			message = generation.message
			response_metadata = dict(message.response_metadata)
			token_usage = response_metadata.get("token_usage")
			if token_usage is not None and hasattr(token_usage, "model_dump"):
				response_metadata["token_usage"] = token_usage.model_dump()
			cleaned_message = message.model_copy(update={"response_metadata": response_metadata})
			cleaned_generations.append(ChatGeneration(message=cleaned_message, generation_info=generation.generation_info))

		super().update(prompt, llm_string + self.settings_key, cleaned_generations)


class AnswerEvaluation:
	def __init__(self, llm_args: LLMArgs, ollama_args: OllamaArgs, answer_eval_output_path: str):
		"""
		Input: llm_args, the judge LLM settings; ollama_args, the Ollama settings, used only for an Ollama model;
		answer_eval_output_path, the folder the judge LLM's replies are cached in, used as given.
		Output: nothing.
		What it does: stores them, creates the folder, then builds the judge LLM once, so every answer reuses it.
		LLMProvider validates it, so a paid model needs ALLOW_PAID_API=1. The judge LLM gets a LangChain SQLite LLM cache
		in answer_eval_output_path, so each of its replies is made once and read back on later runs. LangChain's key
		leaves out max_tokens, the Ollama context length and the Ollama URL, so they are added to it.
		"""
		self.llm_args = llm_args
		self.ollama_args = ollama_args
		self.answer_eval_output_path = answer_eval_output_path

		# 1. The folder the cache is in
		os.makedirs(answer_eval_output_path, exist_ok=True)

		# 2. The judge LLM
		self.answer_eval_llm_provider = LLMProvider(llm_args, ollama_args)

		# 3. The LLM cache of the judge LLM only
		settings_key = (
			f"|max_tokens={llm_args.max_tokens}"
			f"|num_ctx={ollama_args.ollama_context_length}"
			f"|api_base={ollama_args.ollama_api_base}"
		)
		self.answer_eval_llm_provider.chat_model.cache = AnswerEvalLLMCache(os.path.join(answer_eval_output_path, ".langchain.db"), settings_key)

	def evaluate(
		self,
		eval_samples: list[EvalSample],
		answers_by_eval_sample_id: dict[str, str],
		retrieved_contexts_by_eval_sample_id: dict[str, list[str]]
	) -> list[AnswerEval]:
		"""
		Input: eval_samples, the eval samples that were answered; answers_by_eval_sample_id, the answer text of each eval
		sample id; retrieved_contexts_by_eval_sample_id, the retrieved chunk texts of each eval sample id.
		Output: one AnswerEval per eval sample, in the order of eval_samples.
		What it does: looks up the answer and the retrieved contexts of each eval sample by its id, and raises ValueError
		naming an id that is missing from either dict, before anything is judged. For each eval sample and each metric it
		builds one prompt pair, the metric's system prompt and the shared user prompt, sends all the pairs in one batch
		call, and matches each reply back to its eval sample id and metric name. A reply that is not valid JSON with a
		score from 0 to 1 gives that metric a score of 0, and the problem is printed. It then prints the judge LLM's
		calls, tokens and cost.
		"""
		# 1. Look up the answer and the contexts of each eval sample by its id
		for eval_sample in eval_samples:
			if eval_sample.id not in answers_by_eval_sample_id:
				raise ValueError(f"No answer for eval sample {eval_sample.id}.")
			if eval_sample.id not in retrieved_contexts_by_eval_sample_id:
				raise ValueError(f"No retrieved contexts for eval sample {eval_sample.id}.")

		# 2. One prompt pair for each eval sample and each metric, with the id and metric name of each kept in the same order
		prompts = []
		prompt_keys = []
		for eval_sample in eval_samples:
			user_prompt = JUDGE_USER_PROMPT.format(
				question=eval_sample.qus,
				reference_answer=eval_sample.ans,
				context="\n\n".join(retrieved_contexts_by_eval_sample_id[eval_sample.id]),
				answer=answers_by_eval_sample_id[eval_sample.id]
			)
			for metric_name, metric_system_prompt in ANSWER_METRICS:
				prompts.append((metric_system_prompt, user_prompt))
				prompt_keys.append((eval_sample.id, metric_name))

		# 3. One batch call for all the prompts
		llm_responses = self.answer_eval_llm_provider.generate_batch(prompts)
		self.answer_eval_llm_provider.compute_cost()

		# 4. Match each reply back to its eval sample id and metric name
		scores_by_eval_sample_id = {}
		for eval_sample in eval_samples:
			scores_by_eval_sample_id[eval_sample.id] = {}
		for prompt_index in range(len(prompt_keys)):
			eval_sample_id, metric_name = prompt_keys[prompt_index]
			score = self.read_score(llm_responses[prompt_index].text, eval_sample_id, metric_name)
			if score is None:
				print(f"Answer eval : {eval_sample_id} {metric_name}, score 0")
				score = 0.0
			scores_by_eval_sample_id[eval_sample_id][metric_name] = score

		# 5. One AnswerEval per eval sample, in the order of eval_samples
		answer_evals = []
		for eval_sample in eval_samples:
			answer_evals.append(AnswerEval(
				question_id=eval_sample.id,
				scores=scores_by_eval_sample_id[eval_sample.id]
			))
		return answer_evals

	def evaluate_live(self, question_id: str, question: str, answer_text: str, retrieved_context_texts: list[str]) -> AnswerEval:
		"""
		Input: question_id; question; answer_text; retrieved_context_texts.
		Output: an AnswerEval with the faithfulness and relevance scores.
		What it does: judges one live answer. A metric whose reply cannot be read is left out of the scores.
		"""
		user_prompt = LIVE_JUDGE_USER_PROMPT.format(
			question=question,
			context="\n\n".join(retrieved_context_texts),
			answer=answer_text
		)
		prompts = []
		for metric_name, metric_system_prompt in LIVE_ANSWER_METRICS:
			prompts.append((metric_system_prompt, user_prompt))

		llm_responses = self.answer_eval_llm_provider.generate_batch(prompts)

		scores = {}
		for metric_index in range(len(LIVE_ANSWER_METRICS)):
			metric_name = LIVE_ANSWER_METRICS[metric_index][0]
			score = self.read_score(llm_responses[metric_index].text, question_id, metric_name)
			if score is None:
				print(f"Answer eval : {question_id} {metric_name}, not available")
				continue
			scores[metric_name] = score
		return AnswerEval(question_id=question_id, scores=scores)

	def read_score(self, reply_text: str, eval_sample_id: str, metric_name: str) -> float | None:
		"""
		Input: reply_text, the judge's reply; eval_sample_id; metric_name.
		Output: the score from 0 to 1, or None if the reply holds none.
		What it does: reads the "score" of the JSON in the reply and prints the problem if there is none.
		"""
		start = reply_text.find("{")
		end = reply_text.rfind("}")
		if start == -1 or end == -1 or end < start:
			print(f"Answer eval : no JSON in the reply for {eval_sample_id} {metric_name}")
			return None

		try:
			reply_dict = json.loads(reply_text[start:end + 1])
		except json.JSONDecodeError:
			print(f"Answer eval : invalid JSON in the reply for {eval_sample_id} {metric_name}")
			return None

		score = reply_dict.get("score") if isinstance(reply_dict, dict) else None
		if isinstance(score, bool) or not isinstance(score, (int, float)) or score < 0 or score > 1:
			print(f"Answer eval : no score from 0 to 1 in the reply for {eval_sample_id} {metric_name}")
			return None
		return float(score)
