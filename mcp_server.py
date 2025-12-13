"""
MCP Server for Semantic Search

This server exposes semantic search functionality to LLMs via the Model Context Protocol (MCP).
The LLM can actively query the vector database to retrieve relevant documents.

Usage:
    # Install MCP SDK
    pip install mcp

    # Run the server
    python mcp_server.py

    # Configure in Claude Desktop or other MCP client
"""

import json
import os
import pickle
from typing import List, Tuple

import numpy as np
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import TextContent, Tool
from sentence_transformers import SentenceTransformer

# Configuration
EMBEDDINGS_FILE = "doc_embeddings.pkl"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Global state
model = None
documents = []
doc_embeddings = None


def load_search_index():
    """Load the semantic search index."""
    global model, documents, doc_embeddings

    # Load model
    model = SentenceTransformer(MODEL_NAME)

    # Load embeddings
    if os.path.exists(EMBEDDINGS_FILE):
        with open(EMBEDDINGS_FILE, "rb") as f:
            data = pickle.load(f)
            documents = data["documents"]
            doc_embeddings = data["embeddings"]
        print(f"Loaded {len(documents)} documents from {EMBEDDINGS_FILE}")
    else:
        raise FileNotFoundError(
            f"Embeddings file {EMBEDDINGS_FILE} not found. Run main.py first."
        )


def semantic_search(query: str, top_k: int = 5) -> List[Tuple[str, float]]:
    """
    Perform semantic search on the document collection.

    Args:
        query: Search query string
        top_k: Number of results to return

    Returns:
        List of (document, score) tuples
    """
    if model is None or doc_embeddings is None:
        raise RuntimeError("Search index not loaded")

    # Ensure top_k doesn't exceed number of documents
    top_k = min(top_k, len(documents))

    # Embed query
    query_embedding = model.encode(
        query, convert_to_numpy=True, normalize_embeddings=True
    )

    # Compute similarity scores
    scores = doc_embeddings @ query_embedding

    # Get top-k results
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = [(documents[i], float(scores[i])) for i in top_indices]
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
            response = f"Found {len(results)} relevant documents:\n\n"
            for i, (doc, score) in enumerate(results, 1):
                response += f"{i}. [Score: {score:.3f}] {doc}\n"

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
