from schema.context import Context
from schema.prompt import Prompt


# The instructions the answer LLM gets for every question. The refusal sentence is the same as the pipeline's default answer
SYSTEM_PROMPT = """Answer the question using only the context below. The context is a list of numbered blocks, each starting with [n] and its source.
Cite the blocks you used with their numbers, for example [1] or [2][3], right after the statement they support.
If the context does not contain the answer, reply with exactly: I do not know
Do not use any knowledge from outside the context."""

# Input: {context_texts}, {qus}. The context comes first and the question last
USER_PROMPT = """Context:
{context_texts}

Question: {qus}"""


class PromptBuilder:
	def prompt(self, context: Context, qus: str) -> Prompt:
		"""
		Input: context, the Context of one question; qus, the original text of the question.
		Output: the Prompt of the question.
		What it does: keeps the fixed system prompt and fills the user prompt with the context text and the question, the
		context first and the question last.
		"""
		user_prompt = USER_PROMPT.format(context_texts=context.context_texts, qus=qus)
		prompt = Prompt(
			question_id=context.question_id,
			system_prompt=SYSTEM_PROMPT,
			user_prompt=user_prompt
		)
		return prompt
