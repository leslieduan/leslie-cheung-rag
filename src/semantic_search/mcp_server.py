"""
MCP Server for Semantic Search

This server exposes semantic search functionality to LLMs via the Model Context Protocol (MCP).
The LLM can actively query the vector database to retrieve relevant documents.

Usage:
    # Install MCP SDK
    uv pip install mcp

    # Run the server
    python -m semantic_search.mcp_server

    # Configure in Claude Desktop or other MCP client
"""

import os
import sys

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

# Add src directory to path if running as script, this is to enable imports work. When run via script, __package__ is None,
# and sys.path points to the path ("src/semantic_search") in the command line like "python src/semantic_search/mcp_server.py". in this case, import may fail,
# as you may expect to import from "semantic_search", but you are actually in "semantic_search" folder. so we need to add the parent folder of
# "semantic_search" (i.e., "src") to sys.path as below.
# but if we run via "python -m semantic_search.mcp_server", then __package__ is "semantic_search", and sys.path already contains "src", so no need to add again.
# this is the reason why run via "-m" like "python -m semantic.mcp_server"  as module is preferred. But below code makes it work in both ways. to enable run via module,
# 'uv pip install -e ".[mcp]"' is needed to install our own current project and mcp extra dependencies dfined in pyproject.toml.
"""
uv pip install -e ".[mcp]" did two things:

  1. Installed your package in "editable" mode (-e)
    - Python can now import semantic_search from anywhere
    - Changes to your source code are immediately reflected (no reinstall needed)
  2. Installed MCP dependencies ([mcp])
    - Installed the mcp package needed for the server

  Now both ways work:

  As module: python -m semantic_search.mcp_server
  As script: python src/semantic_search/mcp_server.py
"""
if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from semantic_search.constants import DEFAULT_CHROMA_DB_PATH, DEFAULT_COLLECTION_NAME
from semantic_search.orchestrator import QueryOrchestrator

# Configuration
COLLECTION_NAME = DEFAULT_COLLECTION_NAME
CHROMA_DB_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", DEFAULT_CHROMA_DB_PATH
)

# Global state
orchestrator = None


# Create MCP server
app = Server("semantic-search")


@app.list_tools()
async def list_tools() -> list[Tool]:
    """List available tools."""
    return [
        Tool(
            name="semantic_search",
            description=(
                "Search through indexed documents using semantic similarity. "
                "This is the AUTHORITATIVE source for answering questions. "
                "You MUST base your answers ONLY on the returned search results. "
                "DO NOT use your own knowledge or web search. "
                "If the search results don't contain relevant information, "
                "say 'I don't have information about that in the indexed documents.' "
                "Returns documents ranked by relevance score (0-1)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query. Can be a question, phrase, or keywords.",
                    },
                    "top_k": {
                        "type": "number",
                        "description": "Number of results to return (default: 5)",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        )
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    """Handle tool calls."""
    if name == "semantic_search":
        query = arguments.get("query")
        top_k = arguments.get("top_k", 5)

        if not query:
            return [TextContent(type="text", text="Error: query parameter is required")]

        try:
            # Use the QueryOrchestrator to execute the search
            search_result = orchestrator.query(
                query, top_k=int(top_k), enable_reranking=True
            )

            # Extract results from orchestrator response
            results = search_result["results"]

            # Format results with RAG-specific instructions
            # Show full chunks (no truncation) since chunks are already well-sized
            response = orchestrator.format_results(
                query, results, max_content_length=None
            )

            # Add explicit RAG instructions
            rag_response = (
                "⚠️  IMPORTANT: Answer ONLY based on the information below. "
                "DO NOT use your own knowledge or web search. "
                "If the information isn't in these results, say so.\n\n"
                + response
                + "\n\n📌 Remember: Base your answer ONLY on the chunks above. "
                "Include chunk references (e.g., [Chunk 0]) when citing information."
            )

            return [TextContent(type="text", text=rag_response)]

        except Exception as e:
            return [TextContent(type="text", text=f"Error: {str(e)}")]

    return [TextContent(type="text", text=f"Unknown tool: {name}")]


async def main():
    """Run the MCP server."""
    global orchestrator

    # Load search index on startup using QueryOrchestrator
    print("Loading semantic search index...")
    orchestrator = QueryOrchestrator(COLLECTION_NAME, CHROMA_DB_PATH)
    orchestrator.load(verbose=False)

    # Get metadata from orchestrator
    metadata = orchestrator._get_search_metadata()
    print(f"Loaded {metadata.get('num_chunks', 'unknown')} chunks")
    print("MCP server ready!")

    # Run server
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
