import time

from common.args import make_finance_10k_converter_args
from common.args import parse_eval_dataset_converter_config
from evaluation.eval_dataset.convert import convert_finance_10k


def run_eval_dataset_converter(args) -> None:
	"""
	Input: args, the parsed args of the eval dataset converter config.
	Output: nothing.
	What it does: runs the converter the config names, which saves an eval dataset and its metadata.
	"""
	converter_name = args.eval_dataset_converter_converter

	print("\n\nEval dataset converter")
	print(f"Converter : {converter_name}")
	start_time = time.time()

	if converter_name == "finance_10k":
		finance_10k_args = make_finance_10k_converter_args(args)
		convert_finance_10k(finance_10k_args)
	else:
		raise ValueError(f"Unknown converter {converter_name}. The converters are: finance_10k.")

	elapsed_time = time.time() - start_time
	print("\nEval dataset converter time : ", elapsed_time)


if __name__ == "__main__":
	print("\n ------------- Eval dataset converter -------- \n")
	start = time.time()

	"""
	Input: --config and any override flags from the command line.
	Output: nothing.
	What it does: parses the eval dataset converter config and runs the converter.
	"""
	args = parse_eval_dataset_converter_config()
	run_eval_dataset_converter(args)

	elapsed_time = time.time() - start
	print("\n\nElapsed time : ", elapsed_time)
