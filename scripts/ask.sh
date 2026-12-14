# Answers one question with the best setup named in config/ask_config.yaml, with citations.
# Each question gets its own log file.
#
# Usage:
#   ALLOW_PAID_API=1 bash scripts/ask.sh --question "How do I engage 4WD Low?"
#   ALLOW_PAID_API=1 bash scripts/ask.sh --question "..." --answer_eval.run_answer_eval true    # any setting can be overridden, as --{section}.{key}
#
# The answer LLM is paid, so it runs only with ALLOW_PAID_API=1. Needs the Qdrant server for a Qdrant setup.

set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

source ~/pyenv/bin/activate
export PYTHONPATH="$(pwd)/src"

if [ -f .env ]; then
      source .env
fi

mkdir -p log
LOG="log/ask_log_$(date +%Y-%m-%d_%H%M%S).txt"

python3 src/run_ask.py --config config/ask_config.yaml "$@" 2>&1 | tee "$LOG"
