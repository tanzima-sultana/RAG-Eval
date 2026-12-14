# Tunes in one command: the build, the eval dataset step and the benchmark, with the configs in config/ as they are.
# The paths each step makes are passed to the next step, so the configs need no hand edits between steps.
#
# Usage:
#   bash scripts/tune.sh                          # nothing paid is called; stops if a step needs a paid LLM
#   ALLOW_PAID_API=1 bash scripts/tune.sh         # allows the paid eval dataset generation and answer step
#
# Needs the Qdrant server, and the Ollama server for the query LLM.

set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

source ~/pyenv/bin/activate
export PYTHONPATH="$(pwd)/src"

if [ -f .env ]; then
      source .env
fi

mkdir -p log
LOG="log/tune_log_$(date +%Y-%m-%d_%H%M%S).txt"

python3 src/run_tune.py 2>&1 | tee "$LOG"
