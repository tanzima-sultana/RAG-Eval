import contextlib
import sys

import yaml
from mcp.server.mcpserver import MCPServer

from mcp_server.retrieval_service import RetrievalService
from mcp_server.schema import RetrieveResponse
from mcp_server.setup_loader import load_setup


CONFIG_PATH = "mcp_server/config/mcp_server_config.yaml"

TOOL_DESCRIPTION = (
	"Retrieves the passages of the indexed documents that best match a question, best first, each with its source "
	"file and page numbers. It returns passages only, not an answer. The question is searched as written, so rewrite "
	"it first if it needs rewriting."
)


def make_server(service: RetrievalService) -> MCPServer:
	"""
	Input: service.
	Output: an MCPServer.
	What it does: builds the server with its one tool, retrieve.
	"""
	server = MCPServer("rag-retrieval")

	@server.tool(name="retrieve", description=TOOL_DESCRIPTION)
	def retrieve(question: str) -> RetrieveResponse:
		"""
		Input: question.
		Output: a RetrieveResponse.
		What it does: retrieves the chunks of the question.
		"""
		return service.retrieve(question)

	return server


def main() -> None:
	"""
	Input: none.
	Output: nothing.
	What it does: loads the config and the setup, then serves over stdio.
	"""
	# stdout carries the protocol, so what the layers print while loading goes to stderr. While serving, the MCP
	# library does this itself
	with contextlib.redirect_stdout(sys.stderr):
		with open(CONFIG_PATH, encoding="utf-8") as f:
			config = yaml.safe_load(f)
		loaded_setup = load_setup(config["setup_path"])
		service = RetrievalService(loaded_setup, config["use_cache"])
		server = make_server(service)

	server.run("stdio")


if __name__ == "__main__":
	main()
