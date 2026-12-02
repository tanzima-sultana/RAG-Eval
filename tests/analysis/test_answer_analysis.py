"""
test_answer_analysis.py

Tests for analysis.answer_analysis on small hand-built answer evals: what is printed for the meaning of the metrics, the
mean, lowest and highest score of each metric, and the time of a question.
"""

from analysis.answer_analysis import AnswerAnalysis
from schema.answer_eval import AnswerEval


def analyze_and_read(capsys, answer_evals, seconds_by_eval_sample_id):
    """
    Input: capsys; answer_evals; seconds_by_eval_sample_id.
    Output: what the analysis printed.
    What it does: runs the analysis and returns its output text.
    """
    AnswerAnalysis().analyze(answer_evals, seconds_by_eval_sample_id)
    return capsys.readouterr().out


def test_analyze_prints_what_each_metric_means_and_names_one_without_a_meaning(capsys):
    """
    Input: answer evals with the three known metrics and one new metric.
    Output: the printed text.
    What it does: checks the known metrics are printed with their meaning and the new one by its name only.
    """
    answer_evals = [AnswerEval(question_id="e0", scores={"correctness": 1.0, "faithfulness": 1.0, "relevance": 1.0, "tone": 1.0})]

    output = analyze_and_read(capsys, answer_evals, {})

    assert "  correctness : how well the answer matches the reference answer" in output
    assert "  faithfulness : how much of the answer the retrieved context supports" in output
    assert "  relevance : how well the answer addresses the question" in output
    assert "  tone\n" in output


def test_analyze_prints_the_mean_lowest_and_highest_score_of_each_metric(capsys):
    """
    Input: three answer evals.
    Output: the printed text.
    What it does: checks the mean, the lowest and the highest score of a metric, with the question ids of the lowest and
    the highest.
    """
    answer_evals = [
        AnswerEval(question_id="e0", scores={"correctness": 0.8}),
        AnswerEval(question_id="e1", scores={"correctness": 0.2}),
        AnswerEval(question_id="e2", scores={"correctness": 1.0}),
    ]

    output = analyze_and_read(capsys, answer_evals, {})

    assert "Scores over 3 answers" in output
    assert "correctness : mean 0.6667, lowest 0.2000 (e1), highest 1.0000 (e2)" in output


def test_analyze_prints_the_mean_slowest_and_total_time(capsys):
    """
    Input: the seconds of three questions.
    Output: the printed text.
    What it does: checks the mean, the slowest with its id and the total.
    """
    answer_evals = [AnswerEval(question_id="e0", scores={"correctness": 1.0})]
    seconds_by_eval_sample_id = {"e0": 1.0, "e1": 4.0, "e2": 1.0}

    output = analyze_and_read(capsys, answer_evals, seconds_by_eval_sample_id)

    assert "Time to answer a question over 3 questions" in output
    assert "mean 2.00 s, slowest 4.00 s (e1), total 6.00 s" in output


def test_analyze_prints_a_message_for_no_answers(capsys):
    """
    Input: no answer evals.
    Output: the printed text.
    What it does: checks nothing fails and a message is printed.
    """
    output = analyze_and_read(capsys, [], {})

    assert "No answers to analyze." in output
