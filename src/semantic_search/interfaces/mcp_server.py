"""
MCP Server for Semantic Search

This server exposes semantic search functionality to LLMs via the Model Context Protocol (MCP).
The LLM can actively query the vector database to retrieve relevant documents.

Usage:
    # Install MCP SDK
    uv pip install mcp

    # Run the server
    python -m semantic_search.interfaces.mcp_server

    # Configure in Claude Desktop or other MCP client
"""

import os

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool

from semantic_search.constants import DEFAULT_CHROMA_DB_PATH, DEFAULT_COLLECTION_NAME
from semantic_search.core.orchestrator import create_query_orchestrator

# Installation and setup:
# Run 'uv pip install -e ".[mcp]"' which does two things:
#
#   1. Installed your package in "editable" mode (-e)
#      - Python can now import semantic_search from anywhere
#      - Changes to your source code are immediately reflected (no reinstall needed)
#   2. Installed MCP dependencies ([mcp])
#      - Installed the mcp package needed for the server
#
# This file uses absolute imports and can be run either way:
#   ✓ python -m semantic_search.interfaces.mcp_server (recommended)
#   ✓ python src/semantic_search/interfaces/mcp_server.py (also works)


# Construct path to ChromaDB from src/semantic_search/interfaces/ -> project_root/.chroma
DEFAULT_CHROMA_DB_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", DEFAULT_CHROMA_DB_PATH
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
    global orchestrator

    if name == "semantic_search":
        query = arguments.get("query")
        top_k = arguments.get("top_k", 5)

        if not query:
            return [TextContent(type="text", text="Error: query parameter is required")]

        try:
            # Lazy load orchestrator on first query (not during server startup)
            if orchestrator is None:
                import sys

                print(
                    "Loading semantic search index on first query...", file=sys.stderr
                )
                orchestrator = create_query_orchestrator(
                    db_path=DEFAULT_CHROMA_DB_PATH,
                    collection_name=DEFAULT_COLLECTION_NAME,
                )
                orchestrator.load(verbose=False)
                print("✓ Index loaded", file=sys.stderr)

            # Use the QueryOrchestrator to execute the search
            search_result = orchestrator.query(
                query, top_k=int(top_k), enable_reranking=True, verbose=False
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
    import sys

    # IMPORTANT: Don't load heavy models during startup - use lazy loading instead! create_query_orchestrator runs on first query.
    # This allows the MCP server to respond to Claude Desktop quickly,
    # avoiding connection timeouts. Models are loaded on first query.
    # Note: Use stderr for logging in MCP servers (stdout is reserved for JSON-RPC)
    print("MCP server starting (models will load on first query)...", file=sys.stderr)

    print("✓ MCP server ready!", file=sys.stderr)

    # Run server
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
