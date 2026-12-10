#!/usr/bin/env bash
# Starts the MCP server over stdio. The agent runs this script itself, so nothing here may write to stdout.
#
# Usage:
#   bash mcp_server/scripts/mcp_server.sh
#
# Needs a build from scripts/build.sh and the setup file named in mcp_server/config/mcp_server_config.yaml.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../.."

source ~/pyenv/bin/activate
export PYTHONPATH="$(pwd)/src:$(pwd)"

exec python -m mcp_server.server
