# MCP Server Setup for Wikipedia Semantic Search

Complete guide to setting up the MCP (Model Context Protocol) server for agentic RAG with Claude Desktop.

## What is MCP?

**MCP (Model Context Protocol)** is Anthropic's standard for connecting LLMs to external tools and data sources. With MCP, Claude can actively search your Wikipedia index as needed.

## Traditional RAG vs Agentic RAG

### Traditional RAG (Passive)
```
User asks question
  → System retrieves relevant docs
  → LLM receives pre-selected context
  → LLM answers
```

**Limitations:**
- LLM has no control over retrieval
- Can't refine search queries
- Can't request more information
- Fixed retrieval strategy

### Agentic RAG (Active) ⭐
```
User asks question
  → LLM decides what to search for
  → LLM calls semantic_search("his early life")
  → Analyzes results, decides to search more
  → LLM calls semantic_search("his film career")
  → LLM has enough context
  → LLM synthesizes comprehensive answer
```

**Benefits:**
- ✅ LLM actively controls retrieval
- ✅ Can make multiple targeted queries
- ✅ Can refine based on results
- ✅ More intelligent and adaptive

## Prerequisites

1. **Install the package with MCP support:**
   ```bash
   uv pip install -e ".[mcp]"
   ```

2. **Create an index:**
   ```bash
   # Fetch Wikipedia article
   python scripts/wiki_text_process.py

   # Index with semantic chunking
   semantic-index
   ```

3. **Verify MCP server runs:**
   ```bash
   python -m semantic_search.mcp_server
   ```

   You should see:
   ```
   Loading semantic search index...
   Loaded 33 chunks
   MCP server ready!
   ```

## Setup Steps

### Step 1: Install Package

```bash
# Make sure you have MCP dependencies
uv pip install -e ".[mcp]"
```

This installs:
- `mcp` - MCP SDK
- `semantic_search` - Your package (editable mode)

### Step 2: Find Python Path

You need the absolute path to your virtual environment's Python:

```bash
# Get the path
which python

# Example output:
# /Users/yourusername/llms/all-minilm-l6-v2/.venv/bin/python
```

**Copy this path!** You'll need it for the config.

### Step 3: Find Project Path

Get your project's absolute path:

```bash
pwd

# Example output:
# /Users/yourusername/llms/all-minilm-l6-v2
```

**Copy this path too!**

### Step 4: Configure Claude Desktop

Edit Claude Desktop's config file:

**macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
**Windows:** `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "semantic-search": {
      "command": "/Users/yourusername/llms/all-minilm-l6-v2/.venv/bin/python",
      "args": ["-m", "semantic_search.mcp_server"],
      "cwd": "/Users/yourusername/llms/all-minilm-l6-v2",
      "description": "Wikipedia semantic search for Leslie Cheung"
    }
  }
}
```

**Important:**
- Replace `command` with your Python path from Step 2
- Replace `cwd` with your project path from Step 3
- Use **absolute paths**, not relative ones
- Use forward slashes `/` even on Windows

### Step 5: Restart Claude Desktop

Completely quit and restart Claude Desktop for changes to take effect.

### Step 6: Verify Connection

In Claude Desktop, you should see:
- A tools icon or indicator showing MCP servers are connected
- No error messages in the logs

## Testing the MCP Server

### Test 1: Check Server Logs

When Claude Desktop starts, check if the server loaded:

**macOS logs location:**
```bash
# View live logs
tail -f ~/Library/Logs/Claude/mcp*.log

# Or search for your server
grep "semantic-search" ~/Library/Logs/Claude/mcp*.log
```

**Look for:**
```
[semantic-search] Loading semantic search index...
[semantic-search] Loaded 33 chunks
[semantic-search] MCP server ready!
```

### Test 2: Simple Query

Ask Claude:
> "Search for information about Leslie Cheung's early life"

Claude should:
1. Recognize it needs to search
2. Call `semantic_search` tool
3. Return relevant results from the index

### Test 3: Complex Query

Ask Claude:
> "Tell me about Leslie Cheung's film career and music career"

Claude should:
1. Make multiple searches (one for films, one for music)
2. Synthesize information from both
3. Provide a comprehensive answer

### Test 4: Direct Tool Call

Ask Claude:
> "Use the semantic search tool to find information about his death"

Claude should:
1. Explicitly call the tool
2. Show you the search results
3. Summarize the findings

## How the MCP Server Works

### Architecture

```
Claude Desktop
      ↓
  MCP Protocol (stdio)
      ↓
semantic_search.mcp_server
      ↓
SemanticSearcher.search()
      ↓
Returns ranked chunks
      ↓
Claude processes results
```

### Tool Definition

The server exposes one tool:

```python
{
  "name": "semantic_search",
  "description": "Search through Wikipedia documents using semantic similarity",
  "parameters": {
    "query": {
      "type": "string",
      "description": "The search query"
    },
    "top_k": {
      "type": "number",
      "description": "Number of results to return (default: 5)",
      "default": 5
    }
  }
}
```

### Server Code Location

The MCP server is in `src/semantic_search/mcp_server.py`:

```python
# Configuration
INDEX_FILE = os.path.join(
    os.path.dirname(__file__), "..", "..", ".cache", "leslie_cheung_index.pkl"
)

# Tool implementation
@app.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "semantic_search":
        results = searcher.search(query, int(top_k))
        response = searcher.format_results(query, results, max_content_length=300)
        return [TextContent(type="text", text=response)]
```

## Example Conversation

**User:** Tell me about Leslie Cheung's music career

**Claude:** Let me search for information about Leslie Cheung's music career.

```
[Claude calls: semantic_search(query="Leslie Cheung music career", top_k=5)]
```

**Server Returns:**
```
🔍 Query: 'Leslie Cheung music career'
================================================================================

1. [Score: 0.891] 1982–1989: Cantopop success and film crossover
   Words: 234 | Chunk: 6

   Cheung achieved mainstream success with the hit single "Monica" in 1984...

2. [Score: 0.867] 1995–2003: Return to music and Passion Tour
   Words: 198 | Chunk: 12

   His reemergence from musical retirement in the late 1990s...
```

**Claude:** Based on the search results, Leslie Cheung had a remarkable music career. He achieved mainstream success in 1984 with his hit single "Monica" and is regarded as one of the founding fathers of Cantopop. After a brief retirement in 1989, he returned to music in the mid-1990s with experimental work...

Would you like me to search for more specific information about any particular period of his career?

## Switching to Different Wikipedia Articles

### Option 1: Update MCP Server Default

Edit `src/semantic_search/mcp_server.py`:

```python
# Change this line (around line 51):
INDEX_FILE = os.path.join(
    os.path.dirname(__file__), "..", "..", ".cache", "albert_einstein_index.pkl"
)
```

Then restart Claude Desktop.

### Option 2: Multiple MCP Servers

Configure multiple servers in claude_desktop_config.json:

```json
{
  "mcpServers": {
    "leslie-cheung": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "semantic_search.mcp_server"],
      "cwd": "/path/to/project",
      "env": {
        "INDEX_FILE": ".cache/leslie_cheung_index.pkl"
      }
    },
    "albert-einstein": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "semantic_search.mcp_server"],
      "cwd": "/path/to/project",
      "env": {
        "INDEX_FILE": ".cache/einstein_index.pkl"
      }
    }
  }
}
```

(Note: You'll need to modify mcp_server.py to read from environment variable)

## Troubleshooting

### Issue: Server doesn't start

**Check:**
```bash
# 1. Test server manually
python -m semantic_search.mcp_server

# 2. Check if index exists
ls -la .cache/leslie_cheung_index.pkl

# 3. Verify MCP is installed
python -c "import mcp; print('MCP installed')"
```

**Fix:**
```bash
# Reinstall with MCP support
uv pip install -e ".[mcp]"

# Recreate index if missing
semantic-index
```

### Issue: "Module not found: semantic_search"

**Cause:** Package not installed or using wrong Python

**Fix:**
```bash
# Make sure you're using venv Python in config
which python  # Should show .venv/bin/python

# Reinstall package
uv pip install -e ".[mcp]"

# Update claude_desktop_config.json with correct path
```

### Issue: Claude can't see the tool

**Check:**
1. Claude Desktop config file location is correct
2. JSON syntax is valid (use a JSON validator)
3. Absolute paths are correct
4. Server is running (check logs)

**Fix:**
```bash
# Validate config
cat ~/Library/Application\ Support/Claude/claude_desktop_config.json | python -m json.tool

# Check logs
tail -f ~/Library/Logs/Claude/mcp*.log
```

### Issue: Tool calls return errors

**Check server logs:**
```bash
# View errors
grep -i error ~/Library/Logs/Claude/mcp*.log
```

**Common issues:**
- Index file not found → Run `semantic-index`
- Model loading fails → Check internet connection
- Query parsing fails → Check query format

### Issue: Server disconnects

**Causes:**
- Server crashes during load
- Index file corrupted
- Model download interrupted

**Fix:**
```bash
# Regenerate index
rm .cache/leslie_cheung_index.pkl
semantic-index

# Test server
python -m semantic_search.mcp_server
```

## Advanced Configuration

### Adjust Result Count

Edit `src/semantic_search/mcp_server.py`:

```python
# Change default top_k
top_k = arguments.get("top_k", 10)  # Return 10 by default
```

### Adjust Content Length

```python
# Show more/less content in results
response = searcher.format_results(query, results, max_content_length=500)
```

### Add Multiple Indexes

Create a tool that selects the index:

```python
@app.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "search_wikipedia":
        article = arguments.get("article", "leslie_cheung")
        index_file = f".cache/{article}_index.pkl"

        temp_searcher = SemanticSearcher(index_file)
        temp_searcher.load(verbose=False)
        results = temp_searcher.search(query, top_k)
        # ...
```

## Performance Tips

### 1. Keep Model Loaded

The model stays loaded between calls for better performance:
- First call: ~2 seconds (loads model)
- Subsequent calls: ~100ms (model cached)

### 2. Batch Processing

For multiple queries, the model processes them efficiently.

### 3. Index Size

- Small indexes (< 100 chunks): ~50ms search time
- Medium indexes (100-1000 chunks): ~200ms search time
- Large indexes (> 1000 chunks): Consider FAISS

## Next Steps

1. **Index more Wikipedia articles** - Create indexes for different topics
2. **Multiple MCP servers** - Set up one server per topic area
3. **Enhanced metadata** - Add dates, categories, tags to chunks
4. **Hybrid search** - Combine semantic + keyword search
5. **Vector database** - Use FAISS for larger datasets

## Resources

- [Model Context Protocol Docs](https://modelcontextprotocol.io/)
- [MCP GitHub](https://github.com/anthropics/mcp)
- [Claude Desktop Guide](https://support.anthropic.com/en/articles/9487310-using-claude-desktop)
- [MCP SDK Documentation](https://github.com/anthropics/python-mcp-sdk)
