import time

from common.args import parse_args
from common.args import parse_benchmark_config
from common.args import parse_eval_dataset_config
from run_benchmark import main_benchmark
from run_build import run_build
from run_eval_dataset import run_eval_dataset

# The three configs tune runs with, read as they are. Only the paths an earlier step makes are overridden
BUILD_CONFIG_PATH = "config/build_config.yaml"
EVAL_DATASET_CONFIG_PATH = "config/eval_dataset_config.yaml"
BENCHMARK_CONFIG_PATH = "config/benchmark_config.yaml"


def run_tune() -> None:
	"""
	Input: none. Reads the build, eval dataset and benchmark configs.
	Output: nothing.
	What it does: runs the build, the eval dataset step and the benchmark in order, passing the paths each step makes
	to the next step as --section.key overrides. An error in a step stops the run.
	"""
	# 1. Build: keeps the build manifest path and the document list path
	print("\n ------------- Build -------- \n")
	build_start = time.time()
	build_argument_list = ["--config", BUILD_CONFIG_PATH]
	build_args = parse_args(build_argument_list)
	manifest_path, documents_path = run_build(build_args)
	build_elapsed_time = time.time() - build_start
	print(f"\nBuild manifest path : {manifest_path}")
	print(f"Documents path : {documents_path}")
	print("\nBuild step time : ", build_elapsed_time)

	# 2. Eval dataset: reads the document list the build saved, keeps the eval dataset metadata path
	print("\n ------------- Eval dataset -------- \n")
	eval_dataset_start = time.time()
	eval_dataset_argument_list = [
		"--config", EVAL_DATASET_CONFIG_PATH,
		"--documents.documents_path", documents_path
	]
	eval_dataset_args = parse_eval_dataset_config(eval_dataset_argument_list)
	eval_dataset_metadata_path = run_eval_dataset(eval_dataset_args)
	eval_dataset_elapsed_time = time.time() - eval_dataset_start
	print(f"\nEval dataset metadata path : {eval_dataset_metadata_path}")
	print("\nEval dataset step time : ", eval_dataset_elapsed_time)

	# 3. Benchmark: reads the build manifest and the eval dataset metadata of this run
	print("\n ------------- Benchmark -------- \n")
	benchmark_start = time.time()
	benchmark_argument_list = [
		"--config", BENCHMARK_CONFIG_PATH,
		"--inputs.manifest_path", manifest_path,
		"--inputs.eval_dataset_metadata_path", eval_dataset_metadata_path
	]
	benchmark_args = parse_benchmark_config(benchmark_argument_list)
	main_benchmark(benchmark_args)
	benchmark_elapsed_time = time.time() - benchmark_start
	print("\nBenchmark step time : ", benchmark_elapsed_time)


if __name__ == "__main__":
	print("\n ------------- Tune -------- \n")
	start = time.time()

	"""
	Input: none.
	Output: nothing.
	What it does: runs the build, the eval dataset step and the benchmark as one tune run.
	"""
	run_tune()

	elapsed_time = time.time() - start
	print("\n\nElapsed time : ", elapsed_time)
