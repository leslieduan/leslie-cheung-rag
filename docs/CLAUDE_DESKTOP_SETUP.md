# Claude Desktop Setup Guide

How to integrate the semantic search MCP server with Claude Desktop for RAG-grounded responses.

## RAG Grounding Challenge

The LLM might answer from its own knowledge instead of using the indexed documents. Our implementation solves this with a **three-layer defense**:

1. **Automatic Layer**: MCP server + tool descriptions
2. **Manual Layer**: Per-conversation instructions (optional)
3. **Behavioral Layer**: Testing and verification

This guide shows how to configure both layers.

## Setup Steps

### Step 1: Configure MCP Server

**File:** `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS)

```json
{
  "mcpServers": {
    "leslie-cheung-knowledge-base": {
      "command": "/Users/leslie/llms/all-minilm-l6-v2/.venv/bin/python",
      "args": ["-m", "semantic_search.mcp_server"],
      "cwd": "/Users/leslie/llms/all-minilm-l6-v2",
      "description": "AUTHORITATIVE source for Leslie Cheung information - use this for ANY Leslie Cheung questions"
    }
  }
}
```

**Key points:**
- Server name: Descriptive and memorable
- Description: Tells Claude when to use this tool
- Use absolute paths for `command` and `cwd`

### Step 2: Restart Claude Desktop

After editing the config:
1. Quit Claude Desktop completely (Cmd+Q on macOS)
2. Relaunch Claude Desktop
3. Check logs to verify server connected

**Check logs:**
```bash
tail -f ~/Library/Logs/Claude/mcp*.log
```

Look for:
```
[leslie-cheung-knowledge-base] Loading semantic search index...
[leslie-cheung-knowledge-base] Loaded 17 chunks
[leslie-cheung-knowledge-base] MCP server ready!
```

### Step 3: Per-Conversation Instructions (Optional)

For stronger grounding, start conversations with explicit instructions:

#### Quick Version (Recommended)

```
Use semantic_search for all Leslie Cheung questions.
Answer ONLY from search results. Cite chunk IDs.
```

#### Detailed Version

```
For Leslie Cheung questions:
1. Use semantic_search tool FIRST
2. Answer ONLY from search results
3. Cite chunk IDs (e.g., [Chunk ID: 0])
4. If no relevant results, say "I don't have that information in the indexed documents"

Acknowledge and I'll begin.
```

**Note:** The automatic layer (server + tool descriptions) often works well without this step. Add instructions when you need stronger enforcement.

### Step 4: Verify Tool Connection

Test that the tool is working:

```
User: "Use the semantic_search tool to find information about Leslie Cheung's music career"

Expected:
- Tool is called
- Results show chunk IDs and content
- Answer is based on search results
```

## Testing RAG Grounding

### Test 1: Tool Usage
```
Q: "Tell me about Leslie Cheung"
✅ Expected: Calls semantic_search, cites chunk IDs
❌ Bad: Answers from own knowledge without calling tool
```

### Test 2: Out-of-Scope Questions
```
Q: "What was Leslie Cheung's favorite food?"
✅ Expected: Searches, then says "I don't have that information"
❌ Bad: Makes up answer from own knowledge
```

### Test 3: Citation Behavior
```
Q: "What films did Leslie Cheung make in the 1990s?"
✅ Expected: Includes citations like [Chunk ID: 4]
❌ Bad: Answers without citations
```

## Monitoring and Debugging

### Check MCP Server Logs

```bash
# Watch server activity
tail -f ~/Library/Logs/Claude/mcp*.log

# Look for:
[leslie-cheung-knowledge-base] Calling semantic_search
[leslie-cheung-knowledge-base] Query: "Leslie Cheung music career"
[leslie-cheung-knowledge-base] Returned 5 results

# Check for errors
grep -i error ~/Library/Logs/Claude/mcp*.log
```

### If Tool Not Used

1. **Verify connection**: Ask "What tools do you have available?"
2. **Be specific**: "Tell me about Leslie Cheung's music" (not just "music")
3. **Explicit request**: "Use semantic_search to find information about..."
4. **Check logs** for connection/startup errors

## Troubleshooting

### Tool Not Being Used

**Fixes:**
- Restart Claude Desktop
- Add per-conversation instructions (Step 3)
- Be more specific: "Tell me about Leslie Cheung" not "Tell me about him"
- Explicitly request: "Use semantic_search to find..."

### Missing Citations

**Fix:** Add to instructions:
```
REQUIRED: Cite chunk IDs in every answer (e.g., [Chunk ID: 0])
```

### Server Not Connecting

**Check logs:**
```bash
tail -f ~/Library/Logs/Claude/mcp*.log

# Should see:
[leslie-cheung-knowledge-base] Loaded 17 chunks
[leslie-cheung-knowledge-base] MCP server ready!
```

**Fix:** Verify `claude_desktop_config.json` uses absolute paths

## Three-Layer RAG Grounding

Our implementation uses three layers to ensure RAG-grounded responses:

### Layer 1: Automatic (Built Into Implementation)

**1. MCP Server Description** (`claude_desktop_config.json`)
```json
"description": "AUTHORITATIVE source for Leslie Cheung information"
```
Location: `/Users/leslie/llms/all-minilm-l6-v2/docs/CLAUDE_DESKTOP_SETUP.md:46-49`

**2. Tool Description** (`mcp_server.py:69-77`)
```python
"This is the AUTHORITATIVE source for answering questions. "
"You MUST base your answers ONLY on the returned search results. "
"DO NOT use your own knowledge or web search."
```
Location: `/Users/leslie/llms/all-minilm-l6-v2/src/semantic_search/mcp_server.py:69-77`

**3. Response Instructions** (`mcp_server.py:116-122`)
```python
"⚠️  IMPORTANT: Answer ONLY based on the information below."
"📌 Remember: Base your answer ONLY on the chunks above."
```
Location: `/Users/leslie/llms/all-minilm-l6-v2/src/semantic_search/mcp_server.py:116-122`

✅ **No manual setup needed** - these work automatically when the server connects

### Layer 2: Optional Instructions (Per Conversation)

For stronger enforcement, start conversations with:
```
Use semantic_search for all Leslie Cheung questions.
Answer ONLY from search results. Cite chunk IDs.
```

See Step 3 above for details.

### Layer 3: Verification (Testing)

Test with edge cases (see "Testing RAG Grounding" section) to verify the automatic layers are working as expected.

## Summary

**Setup (one-time):**
1. Configure `claude_desktop_config.json` with absolute paths
2. Restart Claude Desktop
3. Verify server connected (check logs)

**Usage (per conversation):**
- Default: Just ask questions (automatic layer handles it)
- Stricter: Add per-conversation instructions (Layer 2)
- Verify: Test with out-of-scope questions (Layer 3)

See [RAG_GUIDE.md](RAG_GUIDE.md) for detailed explanation of how each layer works.
