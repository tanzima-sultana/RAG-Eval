"""
test_server.py

Tests for mcp_server.server: the tool through the MCP server with a fake service, and one end-to-end run of the real
server over stdio. The end-to-end test loads the real indexes, so it runs only with RUN_MCP_E2E=1.
"""

import asyncio
import os

import pytest

from mcp_server.schema import RetrieveResponse
from mcp_server.schema import SetupInfo
from mcp_server.schema import Status
from mcp_server.server import make_server


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CONFIG = {
    "server_instructions": "Test instructions.",
    "tool_description": "Test tool description.",
    "question_id_description": "Test question id description.",
    "question_description": "Test question description.",
}


class FakeService:
    def retrieve(self, question_id, question):
        """
        Input: question_id; question.
        Output: a RetrieveResponse, failed when the question is "fail".
        What it does: stands in for RetrievalService.
        """
        setup = SetupInfo(
            dataset_name="dataset", embedding_model="model", dense_index_type="FAISS", faiss_type="faiss_hnsw",
            nprobe=8, collection_name=None, reranking=True, top_k=20, rerank_top_k=5, cross_encoder_model="encoder",
        )
        state = "successful"
        if question == "fail":
            state = "failed"
        return RetrieveResponse(
            status=Status(state=state, message="", dev_msg=""), question_id=question_id, question=question, chunks=[], setup=setup
        )


def test_the_tool_has_its_descriptions_and_is_read_only():
    server = make_server(FakeService(), CONFIG)
    tools = asyncio.run(server.list_tools())
    tool = tools[0]
    assert tool.name == "retrieve"
    assert tool.description == "Test tool description."
    assert tool.input_schema["properties"]["question_id"]["description"] == "Test question id description."
    assert tool.input_schema["properties"]["question"]["description"] == "Test question description."
    assert tool.annotations.read_only_hint is True
    assert tool.output_schema is not None


def test_a_successful_call_is_not_an_error():
    server = make_server(FakeService(), CONFIG)
    result = asyncio.run(server.call_tool("retrieve", {"question_id": "q1", "question": "What is X?"}))
    assert result.is_error is False
    assert result.structured_content["status"]["state"] == "successful"
    assert result.structured_content["question_id"] == "q1"


def test_a_failed_call_sets_is_error_and_keeps_the_status():
    server = make_server(FakeService(), CONFIG)
    result = asyncio.run(server.call_tool("retrieve", {"question_id": "q1", "question": "fail"}))
    assert result.is_error is True
    assert result.structured_content["status"]["state"] == "failed"


@pytest.mark.skipif(os.environ.get("RUN_MCP_E2E") != "1", reason="loads the real indexes; set RUN_MCP_E2E=1")
def test_the_real_server_over_stdio():
    from mcp import ClientSession
    from mcp import StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def call_once():
        """
        Input: none.
        Output: (tool names, the call result).
        What it does: starts the server with its script, lists the tools and calls retrieve once.
        """
        script = os.path.join(REPO_ROOT, "mcp_server", "scripts", "mcp_server.sh")
        parameters = StdioServerParameters(command="bash", args=[script])
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools = await session.list_tools()
                tool_names = []
                for tool in tools.tools:
                    tool_names.append(tool.name)
                result = await session.call_tool("retrieve", {"question_id": "q1", "question": "What were 3M's net sales in 2022?"})
                return tool_names, result

    tool_names, result = asyncio.run(call_once())
    assert tool_names == ["retrieve"]
    assert result.is_error is False
    assert result.structured_content["status"]["state"] == "successful"
    assert len(result.structured_content["chunks"]) > 0
