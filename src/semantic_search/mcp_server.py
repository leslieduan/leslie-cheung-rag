"""
MCP Server for Semantic Search

This server exposes semantic search functionality to LLMs via the Model Context Protocol (MCP).
The LLM can actively query the vector database to retrieve relevant documents.

Usage:
    # Install MCP SDK
    pip install mcp

    # Run the server
    python -m semantic_search.mcp_server

    # Configure in Claude Desktop or other MCP client
"""

import os
import pickle
import sys
from typing import List, Tuple

import numpy as np
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool
from sentence_transformers import SentenceTransformer

# Add parent directory to path if running as script
if __name__ == "__main__":
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

# Configuration
INDEX_FILE = os.path.join(
    os.path.dirname(__file__), "..", "..", ".cache", "alice_index.pkl"
)
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Global state
model = None
index_data = None


def load_search_index():
    """Load the semantic search index."""
    global model, index_data

    # Load index
    if not os.path.exists(INDEX_FILE):
        raise FileNotFoundError(
            f"Index file {INDEX_FILE} not found. Run scripts/index.py first."
        )

    with open(INDEX_FILE, "rb") as f:
        index_data = pickle.load(f)

    # Load model
    model = SentenceTransformer(MODEL_NAME)

    print(
        f"Loaded {index_data['index_metadata']['num_chunks']} chunks from {INDEX_FILE}"
    )


def semantic_search(query: str, top_k: int = 5) -> List[Tuple[dict, float]]:
    """
    Perform semantic search on the document collection.

    Args:
        query: Search query string
        top_k: Number of results to return

    Returns:
        List of (chunk, score) tuples
    """
    if model is None or index_data is None:
        raise RuntimeError("Search index not loaded")

    # Get all chunk embeddings
    chunk_embeddings = np.array([chunk["embedding"] for chunk in index_data["chunks"]])

    # Ensure top_k doesn't exceed number of chunks
    top_k = min(top_k, len(chunk_embeddings))

    # Embed query
    query_embedding = model.encode(
        query, convert_to_numpy=True, normalize_embeddings=True
    )

    # Compute similarity scores
    scores = chunk_embeddings @ query_embedding

    # Get top-k results
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = [(index_data["chunks"][i], float(scores[i])) for i in top_indices]
    return results


# Create MCP server
app = Server("semantic-search")


@app.list_tools()
async def list_tools() -> list[Tool]:
    """List available tools."""
    return [
        Tool(
            name="semantic_search",
            description=(
                "Search through documents using semantic similarity. "
                "Finds documents that are semantically related to the query, "
                "even if they don't contain exact keyword matches. "
                "Returns documents ranked by relevance score."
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
            results = semantic_search(query, int(top_k))

            # Format results
            response = f"Found {len(results)} relevant chunks:\n\n"
            for i, (chunk, score) in enumerate(results, 1):
                metadata = chunk["metadata"]
                content = chunk["content"]

                # Truncate long content
                if len(content) > 300:
                    display_content = content[:297] + "..."
                else:
                    display_content = content

                chapter = metadata.get("chapter", "Unknown")
                chunk_idx = metadata["chunk_index"]
                words = metadata["word_count"]

                response += f"{i}. [Score: {score:.3f}] {chapter} (Chunk {chunk_idx}, {words} words)\n"
                response += f"   {display_content}\n\n"

            return [TextContent(type="text", text=response)]

        except Exception as e:
            return [TextContent(type="text", text=f"Error: {str(e)}")]

    return [TextContent(type="text", text=f"Unknown tool: {name}")]


async def main():
    """Run the MCP server."""
    # Load search index on startup
    print("Loading semantic search index...")
    load_search_index()
    print("MCP server ready!")

    # Run server
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


if __name__ == "__main__":
    import asyncio

    asyncio.run(main())
