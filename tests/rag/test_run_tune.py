"""
test_run_tune.py

Tests for run_tune and the pieces it needs: the paths run_build and run_eval_dataset return, and the config parsers
reading a given argument list. No model, LLM or Qdrant server is used: every step is replaced with a fake that records
what it was given.
"""

import os
import sys
import types

import pytest
import yaml

import run_build as run_build_module
import run_eval_dataset as run_eval_dataset_module
import run_tune as run_tune_module
from common import paths
from common.args import parse_args
from common.args import parse_benchmark_config
from common.args import parse_eval_dataset_config

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------- run_tune ----------


def install_fake_steps(monkeypatch, failing_step):
    """
    Input: pytest's monkeypatch fixture; failing_step, the step that raises ("build", "eval_dataset", "benchmark") or None.
    Output: a record with calls, the step names in call order, and argument_lists, each parser's argument list by step.
    What it does: replaces the three parsers and the three steps run_tune calls with fakes that record their input.
    """
    record = types.SimpleNamespace(calls=[], argument_lists={})

    def fake_parse_args(argument_list):
        record.argument_lists["build"] = argument_list
        return types.SimpleNamespace(step="build")

    def fake_parse_eval_dataset_config(argument_list):
        record.argument_lists["eval_dataset"] = argument_list
        return types.SimpleNamespace(step="eval_dataset")

    def fake_parse_benchmark_config(argument_list):
        record.argument_lists["benchmark"] = argument_list
        return types.SimpleNamespace(step="benchmark")

    def fake_run_build(args):
        record.calls.append("build")
        if failing_step == "build":
            raise RuntimeError("build failed")
        return "outputs/ds/build/ds_1_abc.json", "outputs/ds/documents/doc_ids_def.json"

    def fake_run_eval_dataset(args):
        record.calls.append("eval_dataset")
        if failing_step == "eval_dataset":
            raise RuntimeError("eval dataset failed")
        return "outputs/ds/eval_dataset/eval_dataset_ghi_metadata.json"

    def fake_main_benchmark(args):
        record.calls.append("benchmark")
        if failing_step == "benchmark":
            raise RuntimeError("benchmark failed")

    monkeypatch.setattr(run_tune_module, "parse_args", fake_parse_args)
    monkeypatch.setattr(run_tune_module, "parse_eval_dataset_config", fake_parse_eval_dataset_config)
    monkeypatch.setattr(run_tune_module, "parse_benchmark_config", fake_parse_benchmark_config)
    monkeypatch.setattr(run_tune_module, "run_build", fake_run_build)
    monkeypatch.setattr(run_tune_module, "run_eval_dataset", fake_run_eval_dataset)
    monkeypatch.setattr(run_tune_module, "main_benchmark", fake_main_benchmark)
    return record


def test_run_tune_runs_the_three_steps_in_order(monkeypatch):
    """
    Input: three fake steps that all succeed.
    Output: the recorded calls.
    What it does: checks the build runs first, then the eval dataset step, then the benchmark.
    """
    record = install_fake_steps(monkeypatch, None)

    run_tune_module.run_tune()

    assert record.calls == ["build", "eval_dataset", "benchmark"]


def test_run_tune_reads_the_build_config_as_it_is(monkeypatch):
    """
    Input: three fake steps that all succeed.
    Output: the build parser's argument list.
    What it does: checks the build gets only its config file, with no override.
    """
    record = install_fake_steps(monkeypatch, None)

    run_tune_module.run_tune()

    assert record.argument_lists["build"] == ["--config", "config/build_config.yaml"]


def test_run_tune_passes_the_document_list_of_the_build_to_the_eval_dataset_step(monkeypatch):
    """
    Input: a fake build that returns a document list path.
    Output: the eval dataset parser's argument list.
    What it does: checks the eval dataset config is read with documents_path overridden by the build's path.
    """
    record = install_fake_steps(monkeypatch, None)

    run_tune_module.run_tune()

    assert record.argument_lists["eval_dataset"] == [
        "--config", "config/eval_dataset_config.yaml",
        "--documents.documents_path", "outputs/ds/documents/doc_ids_def.json"
    ]


def test_run_tune_passes_the_manifest_and_the_metadata_to_the_benchmark(monkeypatch):
    """
    Input: a fake build and a fake eval dataset step that return their paths.
    Output: the benchmark parser's argument list.
    What it does: checks the benchmark config is read with manifest_path and eval_dataset_metadata_path overridden.
    """
    record = install_fake_steps(monkeypatch, None)

    run_tune_module.run_tune()

    assert record.argument_lists["benchmark"] == [
        "--config", "config/benchmark_config.yaml",
        "--inputs.manifest_path", "outputs/ds/build/ds_1_abc.json",
        "--inputs.eval_dataset_metadata_path", "outputs/ds/eval_dataset/eval_dataset_ghi_metadata.json"
    ]


def test_run_tune_stops_after_a_failed_build(monkeypatch):
    """
    Input: a fake build that raises.
    Output: the error and the recorded calls.
    What it does: checks the error is raised and neither later step runs.
    """
    record = install_fake_steps(monkeypatch, "build")

    with pytest.raises(RuntimeError, match="build failed"):
        run_tune_module.run_tune()

    assert record.calls == ["build"]


def test_run_tune_stops_after_a_failed_eval_dataset_step(monkeypatch):
    """
    Input: a fake eval dataset step that raises.
    Output: the error and the recorded calls.
    What it does: checks the error is raised and the benchmark does not run.
    """
    record = install_fake_steps(monkeypatch, "eval_dataset")

    with pytest.raises(RuntimeError, match="eval dataset failed"):
        run_tune_module.run_tune()

    assert record.calls == ["build", "eval_dataset"]


def test_run_tune_raises_a_failed_benchmark(monkeypatch):
    """
    Input: a fake benchmark that raises.
    Output: the error and the recorded calls.
    What it does: checks the benchmark's error is not swallowed.
    """
    record = install_fake_steps(monkeypatch, "benchmark")

    with pytest.raises(RuntimeError, match="benchmark failed"):
        run_tune_module.run_tune()

    assert record.calls == ["build", "eval_dataset", "benchmark"]


# ---------- the paths run_build and run_eval_dataset return ----------


def test_run_build_returns_the_manifest_path_and_the_document_list_path(monkeypatch):
    """
    Input: build args with no chunk type, a fake ingestion and a fake manifest save.
    Output: the two paths run_build returns.
    What it does: checks the manifest path is the saved file and the document list is doc_ids_{ingestion_hash}.json
    in the documents folder.
    """
    def fake_ingestion(ingestion_args, output_path):
        return [], "abc123", "outputs/ds/documents"

    def fake_save_build_manifests(manifests, output_path, dataset_name, dataset_size):
        return "outputs/ds/build/ds_1_xyz.json"

    def fake_make_args(parsed_args):
        return None

    monkeypatch.setattr(run_build_module, "ingestion", fake_ingestion)
    monkeypatch.setattr(run_build_module, "save_build_manifests", fake_save_build_manifests)
    monkeypatch.setattr(run_build_module, "make_ingestion_args", fake_make_args)
    monkeypatch.setattr(run_build_module, "make_embedder_args", fake_make_args)
    monkeypatch.setattr(run_build_module, "make_bm25_indexing_args", fake_make_args)
    build_args = types.SimpleNamespace(
        output_path="outputs/",
        dataset_name="ds",
        dataset_size=1,
        vectordb_types=[],
        chunk_types=[],
        fixed_chunk_overlap=[]
    )

    manifest_path, documents_path = run_build_module.run_build(build_args)

    assert manifest_path == "outputs/ds/build/ds_1_xyz.json"
    assert documents_path == os.path.join("outputs/ds/documents", "doc_ids_abc123.json")


def test_run_eval_dataset_returns_the_metadata_path_the_step_saves_with(monkeypatch):
    """
    Input: a fake eval dataset step and a fake metadata path function.
    Output: the path run_eval_dataset returns.
    What it does: checks the path comes from get_eval_dataset_metadata_path, given the dataset's output folder and the
    same eval dataset and Ollama args.
    """
    record = types.SimpleNamespace(metadata_path_inputs=[])
    eval_dataset_args = types.SimpleNamespace(output_path="outputs/", dataset_name="ds")
    ollama_args = types.SimpleNamespace(api_base="http://ollama-test:11434")

    class FakeEvalDataset:
        def __init__(self, given_eval_dataset_args, given_ollama_args):
            self.given_eval_dataset_args = given_eval_dataset_args

        def compute_eval_dataset(self, output_path):
            return []

    def fake_get_eval_dataset_metadata_path(output_path, given_eval_dataset_args, given_ollama_args):
        record.metadata_path_inputs.append((output_path, given_eval_dataset_args, given_ollama_args))
        return "outputs/ds/eval_dataset/eval_dataset_ghi_metadata.json"

    def fake_make_eval_dataset_config_args(parsed_args):
        return eval_dataset_args

    def fake_make_ollama_args(parsed_args):
        return ollama_args

    monkeypatch.setattr(run_eval_dataset_module, "EvalDataset", FakeEvalDataset)
    monkeypatch.setattr(run_eval_dataset_module, "make_eval_dataset_config_args", fake_make_eval_dataset_config_args)
    monkeypatch.setattr(run_eval_dataset_module, "make_ollama_args", fake_make_ollama_args)
    monkeypatch.setattr(paths, "get_eval_dataset_metadata_path", fake_get_eval_dataset_metadata_path)

    metadata_path = run_eval_dataset_module.run_eval_dataset(types.SimpleNamespace())

    assert metadata_path == "outputs/ds/eval_dataset/eval_dataset_ghi_metadata.json"
    assert len(record.metadata_path_inputs) == 1
    given_output_path, given_eval_dataset_args, given_ollama_args = record.metadata_path_inputs[0]
    assert given_output_path == paths.get_output_path("outputs/", "ds")
    assert given_eval_dataset_args is eval_dataset_args
    assert given_ollama_args is ollama_args


# ---------- the parsers read a given argument list ----------


def copy_config_with_a_changed_value(tmp_path, config_file_name, section, key, value):
    """
    Input: tmp_path; config_file_name, a file in the repo's config folder; section and key of one setting; its new value.
    Output: the path of the copied config.
    What it does: copies the repo's config into tmp_path with that one setting changed.
    """
    with open(os.path.join(REPO_ROOT, "config", config_file_name), encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    config[section][key] = value
    copied_config_path = os.path.join(str(tmp_path), config_file_name)
    with open(copied_config_path, "w", encoding="utf-8") as copied_config_file:
        yaml.safe_dump(config, copied_config_file)
    return copied_config_path


def test_parse_args_reads_the_given_argument_list_not_the_command_line(tmp_path, monkeypatch):
    """
    Input: a build config with dataset_name file_name, an argument list overriding it, and an unrelated command line.
    Output: the parsed args.
    What it does: checks the argument list is read and its override replaces the file's value.
    """
    config_path = copy_config_with_a_changed_value(tmp_path, "build_config.yaml", "ingestion", "dataset_name", "file_name")
    monkeypatch.setattr(sys, "argv", ["pytest", "--unrelated"])

    parsed_args = parse_args(["--config", config_path, "--dataset_name", "override_name"])

    assert parsed_args.dataset_name == "override_name"


def test_parse_eval_dataset_config_reads_the_given_argument_list_not_the_command_line(tmp_path, monkeypatch):
    """
    Input: an eval dataset config, an argument list overriding documents_path, and an unrelated command line.
    Output: the parsed args.
    What it does: checks the argument list is read and its override replaces the file's value.
    """
    config_path = copy_config_with_a_changed_value(
        tmp_path, "eval_dataset_config.yaml", "documents", "documents_path", "file_doc_ids.json"
    )
    monkeypatch.setattr(sys, "argv", ["pytest", "--unrelated"])

    parsed_args = parse_eval_dataset_config(["--config", config_path, "--documents.documents_path", "override_doc_ids.json"])

    assert parsed_args.documents_documents_path == "override_doc_ids.json"


def test_parse_benchmark_config_reads_the_given_argument_list_not_the_command_line(tmp_path, monkeypatch):
    """
    Input: a benchmark config, an argument list overriding manifest_path, and an unrelated command line.
    Output: the parsed args.
    What it does: checks the argument list is read and its override replaces the file's value.
    """
    config_path = copy_config_with_a_changed_value(tmp_path, "benchmark_config.yaml", "inputs", "manifest_path", "file_manifest.json")
    monkeypatch.setattr(sys, "argv", ["pytest", "--unrelated"])

    parsed_args = parse_benchmark_config(["--config", config_path, "--inputs.manifest_path", "override_manifest.json"])

    assert parsed_args.manifest_path == "override_manifest.json"


def test_parse_benchmark_config_still_reads_the_command_line_without_a_list(tmp_path, monkeypatch):
    """
    Input: a benchmark config given on the command line, with an override of manifest_path.
    Output: the parsed args.
    What it does: checks a parser called with no list reads the command line, as the .sh scripts call it.
    """
    config_path = copy_config_with_a_changed_value(tmp_path, "benchmark_config.yaml", "inputs", "manifest_path", "file_manifest.json")
    monkeypatch.setattr(sys, "argv", ["run_benchmark.py", "--config", config_path, "--inputs.manifest_path", "command_line_manifest.json"])

    parsed_args = parse_benchmark_config()

    assert parsed_args.manifest_path == "command_line_manifest.json"
