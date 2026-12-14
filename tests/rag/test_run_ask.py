"""
test_run_ask.py

Tests for run_ask and the ask config parser. No model, LLM or Qdrant server is used: the Pipeline is replaced with a
fake that records what it was given and returns a fixed Response.
"""

import os
import sys
import types
import uuid

import yaml

import run_ask as run_ask_module
from common.args import parse_ask_config


def write_ask_config(tmp_path, run_answer_eval):
    """
    Input: tmp_path; run_answer_eval, the value written for the live answer eval flag.
    Output: the path of the written config.
    What it does: writes an ask config with a setup path, a pipeline config path and that flag.
    """
    config = {
        "inputs": {"setup_path": "outputs/ds/setup/abc.json", "pipeline_config_path": "config/pipeline_config_test.yaml"},
        "answer_eval": {"run_answer_eval": run_answer_eval},
    }
    config_path = os.path.join(str(tmp_path), "ask_config.yaml")
    with open(config_path, "w", encoding="utf-8") as config_file:
        yaml.safe_dump(config, config_file)
    return config_path


def make_fake_response(question_id, question):
    """
    Input: question_id; question.
    Output: a stand-in Response with one value in every field run_ask prints.
    What it does: builds the response the fake Pipeline returns.
    """
    citation = types.SimpleNamespace(number=1, source="manual.pdf", page_numbers=[157], chunk_id="chunk_410")
    return types.SimpleNamespace(
        question=question,
        answer=types.SimpleNamespace(answer_texts="Push the button [1]."),
        citations=[citation],
        retrieved_context_texts=["CONTEXT TEXT THAT IS NOT PRINTED"],
        status="STATUS VALUE",
        latency="LATENCY VALUE",
        query_model="QUERY MODEL VALUE",
        answer_model="ANSWER MODEL VALUE",
        answer_eval_model="ANSWER EVAL MODEL VALUE",
        answer_eval=types.SimpleNamespace(question_id=question_id, scores={"faithfulness": 1.0}),
        answer_eval_latency=0.5,
        cost_usd=0.0026,
    )


def install_fake_pipeline(monkeypatch):
    """
    Input: pytest's monkeypatch fixture.
    Output: a record with init_calls, the Pipeline arguments, and invoke_calls, the invoke arguments.
    What it does: replaces the Pipeline run_ask builds with a fake that records its input.
    """
    record = types.SimpleNamespace(init_calls=[], invoke_calls=[])

    class FakePipeline:
        def __init__(self, pipeline_config_path, best_setup_path):
            record.init_calls.append((pipeline_config_path, best_setup_path))

        def invoke(self, qus_id, qus, **keyword_arguments):
            record.invoke_calls.append((qus_id, qus, keyword_arguments))
            return make_fake_response(qus_id, qus)

    monkeypatch.setattr(run_ask_module, "Pipeline", FakePipeline)
    return record


def test_parse_ask_config_reads_the_config_and_the_question(tmp_path):
    """
    Input: an ask config with run_answer_eval false, and a question.
    Output: the parsed args.
    What it does: checks each setting is read and run_answer_eval becomes a bool.
    """
    config_path = write_ask_config(tmp_path, False)

    parsed_args = parse_ask_config(["--config", config_path, "--question", "How do I engage 4WD Low?"])

    assert parsed_args.setup_path == "outputs/ds/setup/abc.json"
    assert parsed_args.pipeline_config_path == "config/pipeline_config_test.yaml"
    assert parsed_args.run_answer_eval is False
    assert parsed_args.question == "How do I engage 4WD Low?"


def test_parse_ask_config_overrides_a_setting_with_its_flag(tmp_path):
    """
    Input: an ask config with run_answer_eval false, and an override setting it to true.
    Output: the parsed args.
    What it does: checks the override replaces the file's value.
    """
    config_path = write_ask_config(tmp_path, False)

    parsed_args = parse_ask_config(
        ["--config", config_path, "--question", "q", "--answer_eval.run_answer_eval", "true"]
    )

    assert parsed_args.run_answer_eval is True


def test_parse_ask_config_reads_the_command_line_without_a_list(tmp_path, monkeypatch):
    """
    Input: an ask config and a question given on the command line.
    Output: the parsed args.
    What it does: checks the parser reads the command line when no list is given, as ask.sh calls it.
    """
    config_path = write_ask_config(tmp_path, False)
    monkeypatch.setattr(sys, "argv", ["run_ask.py", "--config", config_path, "--question", "command line question"])

    parsed_args = parse_ask_config()

    assert parsed_args.question == "command line question"


def test_run_ask_gives_a_uuid4_question_id_to_the_pipeline(tmp_path, monkeypatch):
    """
    Input: an ask config and a fake Pipeline.
    Output: the question id passed to invoke.
    What it does: checks the id is a valid version 4 UUID and the question is passed as given.
    """
    record = install_fake_pipeline(monkeypatch)
    parsed_args = parse_ask_config(["--config", write_ask_config(tmp_path, False), "--question", "the question"])

    run_ask_module.run_ask(parsed_args)

    assert len(record.invoke_calls) == 1
    question_id, question, keyword_arguments = record.invoke_calls[0]
    assert uuid.UUID(question_id).version == 4
    assert question == "the question"


def test_run_ask_builds_the_pipeline_from_the_config_paths(tmp_path, monkeypatch):
    """
    Input: an ask config and a fake Pipeline.
    Output: the Pipeline arguments.
    What it does: checks the pipeline config path and the setup path come from the ask config.
    """
    record = install_fake_pipeline(monkeypatch)
    parsed_args = parse_ask_config(["--config", write_ask_config(tmp_path, False), "--question", "q"])

    run_ask_module.run_ask(parsed_args)

    assert record.init_calls == [("config/pipeline_config_test.yaml", "outputs/ds/setup/abc.json")]


def test_run_ask_passes_the_live_eval_flag_and_leaves_the_cache_to_the_pipeline_config(tmp_path, monkeypatch):
    """
    Input: an ask config with run_answer_eval true and a fake Pipeline.
    Output: the invoke keyword arguments.
    What it does: checks run_answer_eval is passed and use_cache is not, so the pipeline config decides the cache.
    """
    record = install_fake_pipeline(monkeypatch)
    parsed_args = parse_ask_config(["--config", write_ask_config(tmp_path, True), "--question", "q"])

    run_ask_module.run_ask(parsed_args)

    question_id, question, keyword_arguments = record.invoke_calls[0]
    assert keyword_arguments == {"run_answer_eval": True}


def test_run_ask_prints_every_field_but_the_context_texts(tmp_path, monkeypatch, capsys):
    """
    Input: an ask config and a fake Pipeline with one value in each field.
    Output: the printed text.
    What it does: checks each field has its labelled line and the retrieved context texts are not printed.
    """
    install_fake_pipeline(monkeypatch)
    parsed_args = parse_ask_config(["--config", write_ask_config(tmp_path, False), "--question", "the question"])

    response = run_ask_module.run_ask(parsed_args)
    printed = capsys.readouterr().out

    expected_lines = [
        "Setup : outputs/ds/setup/abc.json",
        f"Question id : {response.answer_eval.question_id}",
        "Question : the question",
        "Answer : Push the button [1].",
        "Citation : [1] manual.pdf, pages [157], chunk chunk_410",
        "Status : STATUS VALUE",
        "Latency : LATENCY VALUE",
        "Query model : QUERY MODEL VALUE",
        "Answer model : ANSWER MODEL VALUE",
        "Answer eval model : ANSWER EVAL MODEL VALUE",
        "Answer eval : {'faithfulness': 1.0}",
        "Answer eval latency : 0.5",
        "Cost USD : 0.0026",
    ]
    for expected_line in expected_lines:
        assert expected_line in printed
    assert "CONTEXT TEXT THAT IS NOT PRINTED" not in printed
