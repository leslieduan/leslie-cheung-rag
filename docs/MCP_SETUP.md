# Setting Up MCP Server for Agentic RAG

## What is MCP?

**MCP (Model Context Protocol)** is Anthropic's standard for connecting LLMs to external tools and data sources. With MCP, Claude (or other LLMs) can actively call your semantic search function as a tool.

## Traditional RAG vs Agentic RAG

### Traditional RAG (Passive)
```
User → System retrieves docs → LLM gets context → Answer
```
- LLM has no control over what it receives
- Can't refine search queries
- Can't request more information

### Agentic RAG (Active) ⭐
```
User → LLM decides to search → Calls semantic_search tool → Gets results
     → LLM analyzes results → Decides to search again with refined query
     → Calls semantic_search again → Gets more results
     → LLM has enough info → Answers
```
- LLM actively controls retrieval
- Can make multiple queries
- Can refine based on results
- More intelligent and adaptive

## Installation

### 1. Install MCP SDK

```bash
pip install mcp
```

### 2. Run the MCP Server

```bash
python mcp_server.py
```

The server will:
- Load the semantic search model
- Load document embeddings from `doc_embeddings.pkl`
- Start listening for MCP requests

### 3. Configure Claude Desktop

Add the MCP server to your Claude Desktop configuration:

**macOS**: `~/Library/Application Support/Claude/claude_desktop_config.json`
**Windows**: `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "semantic-search": {
      "command": "python",
      "args": ["/absolute/path/to/mcp_server.py"],
      "description": "Semantic search for documents"
    }
  }
}
```

**Important**: Replace `/absolute/path/to/` with your actual project path.

### 4. Restart Claude Desktop

After adding the configuration, restart Claude Desktop. You should see the MCP server connected.

## How It Works

### Tool Definition

The MCP server exposes a `semantic_search` tool:

```python
{
  "name": "semantic_search",
  "parameters": {
    "query": "The search query",
    "top_k": "Number of results (default: 5)"
  }
}
```

### Example Conversation

**User**: "How do I maintain my car?"

**Claude**: Let me search for information about car maintenance.

```
[Claude calls: semantic_search(query="car maintenance basics", top_k=5)]
```

**Tool Response**:
```
1. [Score: 0.892] Replacing a car battery safely
2. [Score: 0.847] Fixing transmission problems in a vehicle
3. [Score: 0.654] How to fix a flat tire on a bicycle
...
```

**Claude**: I found some relevant information. Let me search for more specific battery maintenance tips.

```
[Claude calls: semantic_search(query="car battery maintenance tips", top_k=3)]
```

**Tool Response**:
```
1. [Score: 0.923] Replacing a car battery safely
2. [Score: 0.732] Fixing transmission problems in a vehicle
...
```

**Claude**: Based on the documents I found, here's how to maintain your car...

## Benefits of Agentic RAG

### 1. Iterative Refinement
```python
# First query
Claude: semantic_search("python programming")
# Too broad, refine
Claude: semantic_search("python async programming")
# Perfect!
```

### 2. Multi-faceted Research
```python
# Claude can search different aspects
Claude: semantic_search("react hooks")
Claude: semantic_search("react performance optimization")
Claude: semantic_search("react testing")
# Comprehensive answer from multiple searches
```

### 3. Verification
```python
# Claude can verify information
Claude: semantic_search("transformer architecture")
# Gets answer, wants to verify
Claude: semantic_search("attention mechanism")
# Confirms understanding
```

### 4. Adaptive Depth
```python
# Simple question: 1 search
User: "What is RAG?"
Claude: semantic_search("RAG definition")
# Done

# Complex question: multiple searches
User: "How do I build a production RAG system?"
Claude: semantic_search("RAG architecture")
Claude: semantic_search("vector database comparison")
Claude: semantic_search("RAG evaluation metrics")
Claude: semantic_search("RAG production deployment")
# Comprehensive answer
```

## Testing the Server

### Manual Test

```bash
# In one terminal, run the server
python mcp_server.py

# The server is ready when you see:
# Loading semantic search index...
# Loaded 5 documents from doc_embeddings.pkl
# MCP server ready!
```

### Test with Claude Desktop

Once configured, try these prompts:

1. **Simple search**:
   - "Search for information about car repair"
   - Claude should call `semantic_search("car repair")`

2. **Iterative search**:
   - "I need comprehensive information about vehicle maintenance"
   - Claude should make multiple search calls

3. **Specific query**:
   - "Find documents about neural networks"
   - Claude should call `semantic_search("neural networks")`

## Extending the MCP Server

### Add More Tools

```python
@app.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "semantic_search":
        # ... existing code
    elif name == "get_document_by_id":
        # Return full document content
        pass
    elif name == "list_all_documents":
        # List available documents
        pass
    elif name == "hybrid_search":
        # Combine semantic + keyword search
        pass
```

### Add Filtering

```python
def semantic_search(query: str, top_k: int = 5, category: str = None):
    # Filter by category before searching
    if category:
        filtered_docs = [d for d in documents if d.category == category]
    # ... rest of search
```

### Add Metadata

```python
# Store more context
data = {
    "documents": documents,
    "embeddings": embeddings,
    "metadata": [
        {"source": "blog", "date": "2024-01-15", "author": "..."},
        # ...
    ]
}

# Return in results
response += f"{i}. [Score: {score:.3f}] {doc}\n"
response += f"   Source: {metadata['source']}, Date: {metadata['date']}\n"
```

## Troubleshooting

### Server doesn't start
```bash
# Make sure embeddings exist
python main.py  # Generate embeddings first

# Check MCP installation
pip list | grep mcp
```

### Claude can't find the tool
- Check claude_desktop_config.json path
- Verify absolute path to mcp_server.py
- Restart Claude Desktop
- Check server logs for errors

### Tool calls fail
- Ensure embeddings file exists
- Check model loading
- Verify query parameters

## Next Steps

1. **Index more documents**: Add file scanning to index your actual notes/docs
2. **Vector database**: Replace pickle with FAISS/ChromaDB for scalability
3. **Hybrid search**: Combine semantic + keyword search
4. **Metadata filtering**: Add date ranges, categories, tags
5. **Monitoring**: Track which queries Claude makes most often

## Resources

- [MCP Documentation](https://modelcontextprotocol.io/)
- [Anthropic MCP Guide](https://docs.anthropic.com/claude/docs/mcp)
- [MCP GitHub](https://github.com/anthropics/mcp)
- [Example MCP Servers](https://github.com/anthropics/mcp-examples)
