# Converts the questions of another dataset into an eval dataset and its metadata, so the benchmark can use them.
#
# Usage:
#   bash scripts/eval_dataset_converter.sh                                          # the settings in config/eval_dataset_converter_config.yaml
#   bash scripts/eval_dataset_converter.sh --finance_10k.unanswerable_seed 5        # any setting can be overridden for one run, as --{section}.{key}
#
# Needs the downloaded questions of the converter and the documents saved by scripts/build.sh. No LLM call is made.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

source ~/pyenv/bin/activate
export PYTHONPATH="$(pwd)/src"

if [ -f .env ]; then
      source .env
fi

mkdir -p log
LOG="log/eval_dataset_converter_log.txt"

python3 src/run_eval_dataset_converter.py --config config/eval_dataset_converter_config.yaml "$@" 2>&1 | tee "$LOG"
