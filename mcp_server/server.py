import contextlib
import dataclasses
import json
import logging
import sys
from typing import Annotated

import yaml
from mcp.server.mcpserver import MCPServer
from mcp.types import CallToolResult
from mcp.types import TextContent
from mcp.types import ToolAnnotations
from pydantic import Field

from mcp_server.retrieval_service import RetrievalService
from mcp_server.schema import RetrieveResponse
from mcp_server.setup_loader import load_setup


CONFIG_PATH = "mcp_server/config/mcp_server_config.yaml"

logger = logging.getLogger("mcp_server")


def make_server(service: RetrievalService, config: dict) -> MCPServer:
	"""
	Input: service; config, the MCP server config.
	Output: an MCPServer.
	What it does: builds the server with its instructions and its one read-only tool, retrieve.
	"""
	server = MCPServer("rag-retrieval", instructions=config["server_instructions"])

	annotations = ToolAnnotations(read_only_hint=True, idempotent_hint=True, open_world_hint=False)

	@server.tool(name="retrieve", description=config["tool_description"], annotations=annotations)
	def retrieve(
		question_id: Annotated[str, Field(description=config["question_id_description"])],
		question: Annotated[str, Field(description=config["question_description"])]
	) -> Annotated[CallToolResult, RetrieveResponse]:
		"""
		Input: question_id, the caller's id of the question; question.
		Output: a CallToolResult holding the RetrieveResponse, with isError set when its status is failed.
		What it does: retrieves the chunks of the question.
		"""
		response = service.retrieve(question_id, question)
		response_dict = dataclasses.asdict(response)
		return CallToolResult(
			content=[TextContent(type="text", text=json.dumps(response_dict))],
			structured_content=response_dict,
			is_error=response.status.state == "failed"
		)

	return server


def main() -> None:
	"""
	Input: none.
	Output: nothing.
	What it does: loads the config and the setup, then serves over stdio. Exits with code 1 if loading fails.
	"""
	# stdout carries the protocol, so the logs go to stderr
	logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

	# What the layers print while loading also goes to stderr. While serving, the MCP library does this itself
	try:
		with contextlib.redirect_stdout(sys.stderr):
			with open(CONFIG_PATH, encoding="utf-8") as f:
				config = yaml.safe_load(f)
			loaded_setup = load_setup(config["setup_path"])
			service = RetrievalService(loaded_setup, config["use_cache"], config["max_question_length"])
			server = make_server(service, config)
	except Exception:
		logger.exception("The MCP server could not start")
		sys.exit(1)

	logger.info("Serving %s over stdio", config["setup_path"])
	server.run("stdio")


if __name__ == "__main__":
	main()
