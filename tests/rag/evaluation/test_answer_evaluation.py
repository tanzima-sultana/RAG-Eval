"""
test_answer_evaluation.py

Tests for the answer evaluation layer: AnswerEvaluation judges each answer with one prompt per metric in one batch.
No LLM is called: LLMProvider is a fake, and the cache test uses LiteLLM's mock_response.
"""

import os
import types

import pytest
from langchain_litellm import ChatLiteLLM

from common.args import OllamaArgs
from evaluation import answer_evaluation as answer_evaluation_module
from evaluation.answer_evaluation import ANSWER_METRICS
from evaluation.answer_evaluation import AnswerEvalLLMCache
from evaluation.answer_evaluation import AnswerEvaluation
from evaluation.answer_evaluation import LIVE_ANSWER_METRICS
from schema.llm import LLMArgs


class FakeJudgeLLMProvider:
    """
    Stand-in for LLMProvider. It records how it was built and every batch it was asked, and answers each prompt with the
    reply the test set for the metric system prompt and the question in the user prompt.
    """

    built = []
    batches = []
    cost_calls = []
    # (metric system prompt, question text) -> reply text. A prompt not in it gets a score of 0.5
    replies = {}

    def __init__(self, llm_args, ollama_args):
        """
        Input: llm_args and ollama_args, as LLMProvider takes them.
        Output: nothing.
        What it does: records them, and gives the fake a chat model with an empty cache field, like the LangChain chat
        model the cache is attached to.
        """
        FakeJudgeLLMProvider.built.append((llm_args, ollama_args))
        self.chat_model = types.SimpleNamespace(cache=None)

    def generate_batch(self, prompts):
        """
        Input: prompts, a list of (system_prompt, user_prompt) pairs.
        Output: one placeholder reply per pair, in order.
        What it does: records the batch and finds the question of each prompt to pick its reply.
        """
        FakeJudgeLLMProvider.batches.append(prompts)
        llm_responses = []
        for system_prompt, user_prompt in prompts:
            question = user_prompt.split("Question: ", 1)[1].split("\n", 1)[0]
            reply_text = FakeJudgeLLMProvider.replies.get((system_prompt, question), '{"score": 0.5}')
            llm_responses.append(types.SimpleNamespace(text=reply_text))
        return llm_responses

    def compute_cost(self):
        """
        Input: none.
        Output: nothing.
        What it does: records that the cost was asked for.
        """
        FakeJudgeLLMProvider.cost_calls.append("cost")


@pytest.fixture
def fake_judge_llm(monkeypatch):
    """
    Input: pytest's monkeypatch fixture.
    Output: the FakeJudgeLLMProvider class.
    What it does: makes AnswerEvaluation use the fake LLM.
    """
    monkeypatch.setattr(answer_evaluation_module, "LLMProvider", FakeJudgeLLMProvider)
    FakeJudgeLLMProvider.built = []
    FakeJudgeLLMProvider.batches = []
    FakeJudgeLLMProvider.cost_calls = []
    FakeJudgeLLMProvider.replies = {}
    return FakeJudgeLLMProvider


def make_judge_args():
    """
    Input: none.
    Output: (LLMArgs, OllamaArgs) of an Ollama model with small test values.
    What it does: builds the two args by hand.
    """
    llm_args = LLMArgs(llm_model="ollama_chat/llama3.1:8b", max_tokens=100, timeout_seconds=30)
    ollama_args = OllamaArgs(ollama_api_base="http://ollama-test:11434", ollama_context_length=32768)
    return llm_args, ollama_args


def make_eval_sample(eval_sample_id, question, reference_answer="the reference"):
    """
    Input: the id, the question and the reference answer.
    Output: a placeholder eval sample holding only the fields the evaluation reads.
    What it does: builds one eval sample.
    """
    return types.SimpleNamespace(id=eval_sample_id, qus=question, ans=reference_answer)


def make_evaluation(tmp_path):
    """
    Input: tmp_path.
    Output: an AnswerEvaluation built on the fake LLM.
    What it does: builds it with the test args and a folder in tmp_path.
    """
    llm_args, ollama_args = make_judge_args()
    return AnswerEvaluation(llm_args, ollama_args, os.path.join(str(tmp_path), "answer_evals"))


def test_constructor_builds_the_judge_once_and_attaches_the_cache(fake_judge_llm, tmp_path):
    """
    Input: Ollama judge args and a folder that does not exist yet.
    Output: how the judge LLM and its cache were built.
    What it does: checks the folder is created, the LLM is built once from the LLMArgs and OllamaArgs, and an
    AnswerEvalLLMCache in the folder, keyed with the settings LangChain leaves out, is attached to it.
    """
    answer_eval_output_path = os.path.join(str(tmp_path), "answer_evals")
    llm_args, ollama_args = make_judge_args()

    answer_evaluation = AnswerEvaluation(llm_args, ollama_args, answer_eval_output_path)

    assert os.path.isdir(answer_eval_output_path)
    assert fake_judge_llm.built == [(llm_args, ollama_args)]
    cache = answer_evaluation.answer_eval_llm_provider.chat_model.cache
    assert isinstance(cache, AnswerEvalLLMCache)
    assert cache.database_path == os.path.join(answer_eval_output_path, ".langchain.db")
    assert cache.settings_key == "|max_tokens=100|num_ctx=32768|api_base=http://ollama-test:11434"


def test_evaluate_sends_one_prompt_per_sample_and_metric_in_one_batch(fake_judge_llm, tmp_path):
    """
    Input: two eval samples with an answer and contexts each.
    Output: the batch the judge got.
    What it does: checks one batch holds samples x metrics prompt pairs in order, each with the metric's system prompt and a
    user prompt with the question, the reference answer, the contexts and the answer, and the cost is asked for once.
    """
    answer_evaluation = make_evaluation(tmp_path)
    eval_samples = [make_eval_sample("e0", "Who?", "ref 0"), make_eval_sample("e1", "When?", "ref 1")]
    answers = {"e0": "answer 0", "e1": "answer 1"}
    contexts = {"e0": ["chunk a", "chunk b"], "e1": ["chunk c"]}

    answer_evaluation.evaluate(eval_samples, answers, contexts)

    assert len(fake_judge_llm.batches) == 1
    batch = fake_judge_llm.batches[0]
    assert len(batch) == 2 * len(ANSWER_METRICS)
    metric_system_prompts = []
    for metric_name, metric_system_prompt in ANSWER_METRICS:
        metric_system_prompts.append(metric_system_prompt)
    assert [pair[0] for pair in batch] == metric_system_prompts + metric_system_prompts
    assert batch[0][1] == "Question: Who?\n\nReference answer: ref 0\n\nContext:\nchunk a\n\nchunk b\n\nAnswer: answer 0"
    assert batch[len(ANSWER_METRICS)][1] == "Question: When?\n\nReference answer: ref 1\n\nContext:\nchunk c\n\nAnswer: answer 1"
    assert fake_judge_llm.cost_calls == ["cost"]


def test_evaluate_matches_the_scores_to_the_ids_whatever_order_the_dicts_are_filled(fake_judge_llm, tmp_path):
    """
    Input: two eval samples whose answer and context dicts are filled in the opposite order, with a different reply for
    each metric of the first.
    Output: the AnswerEvals.
    What it does: checks each AnswerEval holds the scores of its own id, in the metric order, and the list is in the
    order of the eval samples.
    """
    answer_evaluation = make_evaluation(tmp_path)
    eval_samples = [make_eval_sample("e0", "Who?"), make_eval_sample("e1", "When?")]
    answers = {}
    answers["e1"] = "answer 1"
    answers["e0"] = "answer 0"
    contexts = {}
    contexts["e1"] = ["chunk c"]
    contexts["e0"] = ["chunk a"]
    fake_judge_llm.replies[(ANSWER_METRICS[0][1], "Who?")] = '{"score": 0.2}'
    fake_judge_llm.replies[(ANSWER_METRICS[1][1], "Who?")] = '{"score": 0.4}'
    fake_judge_llm.replies[(ANSWER_METRICS[2][1], "Who?")] = '{"score": 1}'

    answer_evals = answer_evaluation.evaluate(eval_samples, answers, contexts)

    assert [answer_eval.question_id for answer_eval in answer_evals] == ["e0", "e1"]
    assert answer_evals[0].scores == {"correctness": 0.2, "faithfulness": 0.4, "relevance": 1.0}
    assert answer_evals[1].scores == {"correctness": 0.5, "faithfulness": 0.5, "relevance": 0.5}


def test_evaluate_raises_for_an_id_missing_from_a_dict_before_judging(fake_judge_llm, tmp_path):
    """
    Input: an eval sample with no answer, and one with no contexts.
    Output: ValueError naming the id.
    What it does: checks nothing is sent to the judge.
    """
    answer_evaluation = make_evaluation(tmp_path)
    eval_samples = [make_eval_sample("e0", "Who?")]

    with pytest.raises(ValueError, match="No answer for eval sample e0"):
        answer_evaluation.evaluate(eval_samples, {}, {"e0": ["chunk"]})
    with pytest.raises(ValueError, match="No retrieved contexts for eval sample e0"):
        answer_evaluation.evaluate(eval_samples, {"e0": "answer"}, {})

    assert fake_judge_llm.batches == []


@pytest.mark.parametrize("reply_text", [
    "I think it is good",
    "{not json}",
    '{"result": 1}',
    '{"score": "high"}',
    '{"score": 1.5}',
    '{"score": -0.1}',
    '{"score": true}',
    "[0.5]",
])
def test_evaluate_gives_a_score_of_0_to_a_bad_reply_of_one_metric_only(fake_judge_llm, tmp_path, reply_text, capsys):
    """
    Input: one reply that is not JSON, has no score, or has a score that is not a number from 0 to 1, for one metric.
    Output: the AnswerEval and what was printed.
    What it does: checks that metric gets 0, the problem is printed, and the other metrics keep their scores.
    """
    answer_evaluation = make_evaluation(tmp_path)
    eval_samples = [make_eval_sample("e0", "Who?")]
    fake_judge_llm.replies[(ANSWER_METRICS[1][1], "Who?")] = reply_text

    answer_evals = answer_evaluation.evaluate(eval_samples, {"e0": "answer"}, {"e0": ["chunk"]})

    assert answer_evals[0].scores == {"correctness": 0.5, "faithfulness": 0.0, "relevance": 0.5}
    assert "e0 faithfulness, score 0" in capsys.readouterr().out


def test_evaluate_reads_the_json_around_other_text(fake_judge_llm, tmp_path):
    """
    Input: a reply with text before and after the JSON.
    Output: the AnswerEval.
    What it does: checks the score is read from the JSON between the first "{" and the last "}".
    """
    answer_evaluation = make_evaluation(tmp_path)
    eval_samples = [make_eval_sample("e0", "Who?")]
    fake_judge_llm.replies[(ANSWER_METRICS[0][1], "Who?")] = 'Here is my score: {"score": 0.75} Thank you.'

    answer_evals = answer_evaluation.evaluate(eval_samples, {"e0": "answer"}, {"e0": ["chunk"]})

    assert answer_evals[0].scores["correctness"] == 0.75


def test_evaluate_live_judges_faithfulness_and_relevance_without_a_reference_answer(fake_judge_llm, tmp_path):
    """
    Input: one live question with its answer and contexts.
    Output: the AnswerEval and the batch the judge got.
    What it does: checks only the two live metrics are judged, with a prompt that has no reference answer.
    """
    answer_evaluation = make_evaluation(tmp_path)

    answer_eval = answer_evaluation.evaluate_live("q1", "Who?", "the answer", ["chunk a", "chunk b"])

    assert answer_eval.question_id == "q1"
    assert answer_eval.scores == {"faithfulness": 0.5, "relevance": 0.5}
    assert len(fake_judge_llm.batches) == 1
    assert len(fake_judge_llm.batches[0]) == len(LIVE_ANSWER_METRICS)
    assert fake_judge_llm.batches[0][0][1] == "Question: Who?\n\nContext:\nchunk a\n\nchunk b\n\nAnswer: the answer"


def test_evaluate_live_leaves_out_a_metric_whose_reply_cannot_be_read(fake_judge_llm, tmp_path, capsys):
    """
    Input: an unreadable reply for faithfulness.
    Output: the AnswerEval.
    What it does: checks faithfulness is left out instead of scored 0.
    """
    answer_evaluation = make_evaluation(tmp_path)
    fake_judge_llm.replies[(LIVE_ANSWER_METRICS[0][1], "Who?")] = "I think it is good"

    answer_eval = answer_evaluation.evaluate_live("q1", "Who?", "the answer", ["chunk a"])

    assert answer_eval.scores == {"relevance": 0.5}
    assert "q1 faithfulness, not available" in capsys.readouterr().out


def test_answer_eval_llm_cache_gives_the_saved_reply_back(tmp_path):
    """
    Input: the same prompt asked twice, through two caches on the same file, with a different mocked reply each time.
    Output: both replies.
    What it does: checks the second ask reads the first reply back as plain text, with LiteLLM's usage saved as a dict.
    """
    database_path = os.path.join(str(tmp_path), ".langchain.db")
    settings_key = "|max_tokens=100|num_ctx=32768|api_base=http://localhost:11434"
    messages = [("user", "Question: What is X? Answer: Y")]

    replies = []
    for mock_reply in ['{"score": 0.1}', '{"score": 0.9}']:
        chat_model = ChatLiteLLM(
            model="ollama_chat/llama3.1:8b",
            max_tokens=100,
            request_timeout=30,
            api_base="http://localhost:11434",
            model_kwargs={"num_ctx": 32768, "mock_response": mock_reply},
        )
        chat_model.cache = AnswerEvalLLMCache(database_path, settings_key)
        replies.append(chat_model.invoke(messages))

    assert replies[0].text == '{"score": 0.1}'
    assert replies[1].text == '{"score": 0.1}'
    assert isinstance(replies[1].response_metadata["token_usage"], dict)
