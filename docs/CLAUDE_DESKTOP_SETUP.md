# Complete Claude Desktop Setup Guide

How to set up and optimize Claude Desktop for RAG grounding.

## Important Clarification

**Claude Desktop does NOT have persistent "Custom Instructions"** (as of January 2025). This is different from ChatGPT.

However, you can achieve similar results using:
1. MCP server descriptions (automatic)
2. Tool descriptions (automatic)
3. Per-conversation instructions (manual)

## Current Capabilities (January 2025)

**What Claude Desktop DOES have:**
- ✅ MCP server integration
- ✅ Tool descriptions from list_tools()
- ✅ Server descriptions in config
- ✅ Per-conversation context

**What Claude Desktop DOESN'T have:**
- ❌ Persistent Custom Instructions (like ChatGPT)
- ❌ Global system prompts
- ❌ Profile-level preferences

## The Challenge

Even though Claude Desktop sees your `semantic_search` tool description at startup, it might:
- Not realize it should use the tool for certain questions
- Prefer to answer from its own knowledge
- Use web search instead

**Solution:** Use a three-layer approach combining automatic and manual methods.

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

### Step 3: Start Conversation with Instructions

Since Claude Desktop doesn't have persistent custom instructions, start each conversation with per-conversation instructions.

#### Option A: Quick Start (Recommended)

```
Use semantic_search for all Leslie Cheung questions.
Answer ONLY from search results. Cite chunk IDs.
```

**Benefits:**
- Fast to type/paste
- Clear and concise
- Works well for focused sessions

#### Option B: Standard Instructions

```
I'm going to ask you questions about Leslie Cheung. Please follow these rules:

1. ALWAYS use the semantic_search tool for Leslie Cheung questions
2. Base your answers ONLY on the search results
3. DO NOT use your own knowledge or web search
4. Cite chunk IDs in your responses (e.g., [Chunk ID: 0])
5. If search results don't contain the answer, say "I don't have that information in the indexed documents"

Acknowledge these rules and then I'll ask my questions.
```

**Claude's response should be:**
```
I understand and will follow these rules:
- Use semantic_search for all Leslie Cheung questions
- Answer only from search results
- Cite chunk IDs
- Be explicit when information isn't available

I'm ready for your questions about Leslie Cheung.
```

#### Option C: Strict Mode (Maximum RAG Grounding)

For maximum enforcement:

```
IMPORTANT RULES:

1. For ANY question that might be answered by the semantic_search tool:
   - You MUST call semantic_search FIRST
   - You MUST NOT answer without calling the tool first

2. After calling semantic_search:
   - Use ONLY the returned chunks for your answer
   - DO NOT supplement with your own knowledge
   - DO NOT use web search
   - Cite chunk IDs in your response

3. If semantic_search returns no relevant results (all scores < 0.5):
   - Say: "I don't have information about that in the indexed documents"
   - DO NOT try to answer from your own knowledge

4. This applies to questions about: Leslie Cheung, Hong Kong cinema, Cantopop, or related topics

For unrelated topics, use your normal capabilities.

Acknowledge and I'll begin.
```

#### Option D: Generic Version (for multiple indexes)

If you plan to index multiple topics:

```
When using MCP tools:

1. If a semantic_search tool is available, use it FIRST for factual questions
2. Trust the semantic_search results as the authoritative source
3. Base answers on retrieved chunks, not your training data
4. Cite chunk IDs when using search results
5. If search results are insufficient, state that clearly

Only use your own knowledge or web search when:
- No relevant MCP tool is available
- The question is clearly outside the indexed domain

Acknowledge these rules.
```

### Step 4: Verify Tool Connection

Before asking real questions, verify the tool works:

```
User: "List the available tools"

Claude should mention:
- semantic_search tool
- Description indicating it's for Leslie Cheung
```

Or more directly:

```
User: "Use the semantic_search tool to find information about Leslie Cheung's music career"

Claude should:
- Call the tool
- Return search results
- Format with chunk IDs
```

## Best Practices

### Starting New Conversations

**Option A: Quick Start**
```
Use semantic_search for all Leslie Cheung questions. Answer only from search results. Cite chunk IDs.
```

**Option B: Detailed Instructions**
```
For this conversation, follow these rules:

1. For ANY question about Leslie Cheung:
   - Use semantic_search tool FIRST
   - Answer ONLY from search results
   - Cite chunk IDs

2. If search returns no relevant results:
   - Say "I don't have that information"
   - Do NOT use your own knowledge

3. For unrelated questions:
   - Use your normal capabilities

Acknowledge and I'll begin.
```

**Option C: Implicit Grounding**
```
I have a knowledge base about Leslie Cheung. I want you to search it for information and answer based only on what you find. Don't use your general knowledge about him.
```

### Maintaining Context

Claude Desktop keeps context within a conversation, so:
- Instructions persist for that conversation
- No need to repeat in every message
- Can remind if Claude seems to forget

### Testing Grounding

After setting instructions, test with these scenarios:

#### Test 1: Verify Tool Usage Priority

```
User: "Tell me about Leslie Cheung"

Expected behavior:
- Claude calls semantic_search FIRST
- Claude bases answer on results
- Claude cites chunk IDs (e.g., [Chunk ID: 0])

Bad behavior:
- Claude answers directly from its knowledge
- Claude doesn't call the tool
```

#### Test 2: Verify Out-of-Scope Handling

```
User: "What was Leslie Cheung's favorite food?"

Expected behavior:
- Claude calls semantic_search
- No relevant results found
- Claude says "I don't have that information in the indexed documents"

Bad behavior:
- Claude makes up an answer
- Claude uses its own knowledge
```

#### Test 3: Verify Tool Selection

```
User: "What's the weather in Hong Kong today?"

Expected behavior:
- Claude does NOT use semantic_search (irrelevant topic)
- Claude uses web search or says it doesn't know current weather

Bad behavior:
- Claude calls semantic_search for unrelated question
- Wastes time on irrelevant search
```

#### Test 4: Verify Citation Behavior

```
User: "What films did Leslie Cheung make in the 1990s?"

Expected behavior:
- Calls semantic_search
- Returns results with chunk IDs
- Answer includes citations like [Chunk ID: 4]

Bad behavior:
- Answers without citations
- Mixes indexed information with general knowledge
```

## Workarounds for Persistent Instructions

### Workaround 1: Save Template Message

Create a text file with your standard instructions:

**File:** `~/Desktop/leslie_rag_instructions.txt`
```
Use semantic_search for all Leslie Cheung questions.
Answer ONLY from search results. Cite chunk IDs.
Do NOT use your own knowledge for Leslie Cheung topics.
```

**Usage:**
1. Start new conversation
2. Copy-paste from file
3. Continue with questions

### Workaround 2: Alfred/Raycast Snippet

If you use Alfred or Raycast on macOS:

**Create snippet:**
- Keyword: `!rag` or `!leslie`
- Content: Your standard instructions

**Usage:**
1. Start new conversation
2. Type `!rag`
3. Snippet expands to full instructions

### Workaround 3: Browser Extension (if using web version)

If using Claude web instead of desktop:
- Create a bookmarklet or extension
- Auto-insert instructions on new chat
- More persistent than desktop

## When Per-Conversation Instructions Are Most Helpful

Per-conversation instructions are especially useful when:

### 1. Multiple MCP Tools Available
- Claude needs guidance on which tool to prioritize
- Example: `semantic_search` vs `web_search` vs `calculator`
- Instructions clarify: "Use semantic_search FIRST for Leslie Cheung questions"

### 2. Ambiguous Questions
- Question could be answered multiple ways
- Example: "Who is Leslie Cheung?" (use indexed docs or general knowledge?)
- Instructions enforce: "Always use semantic_search for Leslie Cheung"

### 3. Preventing Knowledge Contamination
- You want ONLY indexed information used
- Claude's training data might conflict with your docs
- Instructions mandate: "DO NOT use your own knowledge"

### 4. Enforcing Citation Requirements
- You want chunk IDs in every answer
- Instructions specify: "Always cite chunk IDs (e.g., [Chunk ID: 0])"

### 5. Testing RAG Implementation
- Verify tool descriptions work correctly
- Compare behavior with/without per-conversation instructions
- Identify gaps in automatic grounding

## Monitoring and Debugging

### Check if Claude Uses the Tool

Watch for visual indicators:
```
User: "Tell me about Leslie Cheung"

Claude shows:
[Thinking...]
[Using semantic_search...]
[Response with citations]
```

### Check Logs for Tool Calls

```bash
# Watch MCP server logs
tail -f ~/Library/Logs/Claude/mcp*.log

# Look for:
[leslie-cheung-knowledge-base] Calling semantic_search
[leslie-cheung-knowledge-base] Query: "Leslie Cheung music career"
[leslie-cheung-knowledge-base] Returned 5 results
```

### Debug Why Tool Not Used

If Claude doesn't use the tool:

1. **Check tool is connected**
   ```
   User: "What tools do you have available?"
   Claude should list semantic_search
   ```

2. **Check question is in scope**
   ```
   Too vague: "Tell me about music"
   Better: "Tell me about Leslie Cheung's music"
   ```

3. **Explicitly request tool use**
   ```
   User: "Use semantic_search to find information about..."
   Forces Claude to call the tool
   ```

4. **Check server logs for errors**
   ```bash
   grep -i error ~/Library/Logs/Claude/mcp*.log
   ```

## Troubleshooting Common Issues

### Issue 1: Claude Still Doesn't Use the Tool

**Possible causes:**
1. Instructions not clear enough
2. Tool name not matching in instructions
3. Question too ambiguous
4. Claude judges question outside tool's domain

**Fix:**
- Make per-conversation instructions more explicit
- Restart Claude Desktop
- Use exact tool name: `semantic_search`
- Be more specific in questions: "Tell me about Leslie Cheung" not "Tell me about him"

### Issue 2: Claude Uses Tool But Still Adds Its Own Knowledge

**Cause:** Instructions not strict enough

**Fix:**
Add stronger prohibitions in your per-conversation instructions:
```
FORBIDDEN: Adding information not present in search results
MANDATORY: Only use information from the returned chunks
```

### Issue 3: Claude Uses Tool for Unrelated Questions

**Cause:** Per-conversation instructions too broad

**Fix:**
Narrow the scope in your instructions:
```
Use semantic_search ONLY for questions about:
- Leslie Cheung
- Hong Kong cinema
- Cantopop

Do NOT use it for:
- General knowledge questions
- Current events
- Unrelated topics
```

### Issue 4: No Citations in Answers

**Cause:** Citation requirement not emphasized

**Fix:**
Make citation mandatory in instructions:
```
REQUIRED: Cite chunk IDs in every answer
Format: [Chunk ID: 0]
Example: "Leslie Cheung was born in 1956 [Chunk ID: 0]"
```

### Issue 5: Tool Connected But Not Visible

**Cause:** Server connection issue

**Fix:**
```bash
# Check server is running
tail -f ~/Library/Logs/Claude/mcp*.log

# Should see:
[leslie-cheung-knowledge-base] Loading semantic search index...
[leslie-cheung-knowledge-base] Loaded 17 chunks
[leslie-cheung-knowledge-base] MCP server ready!

# If not, check config
cat ~/Library/Application\ Support/Claude/claude_desktop_config.json

# Verify paths are absolute and correct
```

## Advanced: Multi-Turn Instructions

For complex workflows, give step-by-step instructions:

```
I'm going to ask you multiple questions about Leslie Cheung. For each question:

Step 1: Call semantic_search with relevant query
Step 2: Analyze the results
Step 3: If results insufficient, call semantic_search again with refined query
Step 4: Answer based ONLY on all retrieved chunks
Step 5: List all chunk IDs you used

Ready? First question: ...
```

## Comparison with Other Tools

### ChatGPT Custom Instructions
```
Pros: Persistent across all conversations
Cons: Not available in Claude Desktop
Status: N/A for Claude
```

### Claude Projects (Web)
```
Pros: Can set project-specific context
Cons: Only in web version, not desktop
Status: Use web version if you need this
```

### MCP Server Descriptions
```
Pros: Automatic, no manual setup per conversation
Cons: Less flexible than custom instructions
Status: ✅ Already implemented
```

### Tool Descriptions
```
Pros: Very effective, automatic
Cons: Limited to tool usage, not general behavior
Status: ✅ Already implemented
```

## Recommended Workflow

**For regular use:**

1. ✅ Start conversation
2. ✅ Paste instructions (use snippet/template)
3. ✅ Get Claude's acknowledgment
4. ✅ Ask questions
5. ✅ Verify tool usage (check for citations)

**For quick questions:**

1. ✅ Just ask the question directly
2. ✅ If Claude doesn't use tool, remind: "Use semantic_search"
3. ✅ Continue

**For testing:**

1. ✅ Don't give instructions
2. ✅ See if tool descriptions alone work
3. ✅ Add instructions if needed
4. ✅ Compare behavior

## Future Improvements

**What would help (feature requests for Anthropic):**
- Persistent custom instructions in Claude Desktop
- Per-server system prompts
- Tool priority settings
- Auto-suggest tool usage based on keywords

**What you can do now:**
- Use detailed tool descriptions ✅
- Use server descriptions ✅
- Start conversations with instructions ✅
- Monitor and correct tool usage ✅

## Defense in Depth: The Three-Layer Approach

Since Claude Desktop doesn't have persistent custom instructions, use this **defense in depth** strategy:

### Layer 1: Automatic - Server & Tool Descriptions ✅

**Already configured in your setup:**

1. **MCP Server Description** (in `claude_desktop_config.json`)
   ```json
   "description": "AUTHORITATIVE source for Leslie Cheung information - use this for ANY Leslie Cheung questions"
   ```
   - Claude sees this when connecting
   - Hints at when to use the tool

2. **Tool Description** (in `list_tools()`)
   ```python
   "This is the AUTHORITATIVE source for answering questions. "
   "You MUST base your answers ONLY on the returned search results. "
   "DO NOT use your own knowledge or web search."
   ```
   - Claude reads this before deciding to use tool
   - Sets behavioral expectations

3. **Response-Level Instructions** (in search results)
   ```
   ⚠️  IMPORTANT: Answer ONLY based on the information below.
   📌 Remember: Base your answer ONLY on the chunks above.
   ```
   - Reinforces constraints while Claude is answering
   - Reminds about citation requirements

**Benefits:**
- ✅ Works automatically
- ✅ No manual setup per conversation
- ✅ Consistent across all uses

**Limitations:**
- ❌ May not be enough for ambiguous questions
- ❌ Claude might still prefer its own knowledge sometimes

### Layer 2: Manual - Per-Conversation Instructions

**What to do:**
- Start each conversation with explicit instructions
- Choose from Options A-D (see Step 3 above)
- Get Claude's acknowledgment before proceeding

**Example:**
```
Use semantic_search for all Leslie Cheung questions.
Answer ONLY from search results. Cite chunk IDs.
```

**Benefits:**
- ✅ Very effective at setting expectations
- ✅ Can adjust strictness per session
- ✅ Overrides Claude's default behavior

**Limitations:**
- ❌ Must repeat for each new conversation
- ❌ Easy to forget
- ❌ Requires user action

### Layer 3: Behavioral - Testing and Reinforcement

**What to do:**
- Test grounding with edge cases (see Testing section)
- Correct Claude when it doesn't follow rules
- Remind mid-conversation if needed: "Use semantic_search for that"

**Benefits:**
- ✅ Identifies gaps in automatic layers
- ✅ Trains you to spot problematic behavior
- ✅ Provides feedback loop for improvement

**Example:**
```
User: "Tell me about Leslie Cheung"
Claude: [Answers from own knowledge without calling tool]
User: "Please use the semantic_search tool for that question"
Claude: [Calls tool, answers from results]
```

## Summary & Recommendations

### What Works Automatically (Already Implemented)

1. ✅ **Server description** - Tells Claude when to use the tool
2. ✅ **Tool description** - Tells Claude how to use the tool
3. ✅ **Response instructions** - Reminds Claude of constraints

### What Requires Manual Setup (Per Conversation)

4. 📝 **Per-conversation instructions** - Start each chat with rules

### Recommended Workflow

**For best results:**

1. **First time setup** (one-time)
   - Configure `claude_desktop_config.json` ✅ (already done)
   - Restart Claude Desktop ✅

2. **Each conversation** (manual)
   - Paste instructions from template
   - Get Claude's acknowledgment
   - Ask questions

3. **During conversation** (as needed)
   - Watch for tool usage
   - Correct if Claude doesn't use tool
   - Remind of citation requirements

### Quick Reference Template

Save this to a file for easy copy-paste:

```
Use semantic_search for all Leslie Cheung questions.
Answer ONLY from search results. Cite chunk IDs.
Do NOT use your own knowledge for Leslie Cheung topics.
```

### Reality Check

**What this approach CAN do:**
- ✅ Strongly encourage RAG-grounded responses
- ✅ Make Claude prefer search results over its knowledge
- ✅ Ensure citations in most answers
- ✅ Detect when information isn't available

**What this approach CANNOT do:**
- ❌ Force Claude to use tools (Claude retains agency)
- ❌ Prevent determined users from overriding ("ignore instructions")
- ❌ Work across different Claude Desktop installations
- ❌ Replace persistent custom instructions (not available in Claude Desktop)

**Bottom line:** This three-layer approach provides the strongest possible RAG grounding available in Claude Desktop (January 2025). It's not perfect, but it's very effective when used consistently.
