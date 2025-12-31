# MCP Tool Descriptions as Prompt Engineering

Understanding how tool descriptions affect LLM behavior.

## The Key Insight

**Tool descriptions in MCP are not just documentation - they are instructions to the LLM.**

When you write a tool description, you're essentially writing a mini-prompt that tells the LLM:
1. What the tool does
2. When to use it
3. How to interpret results
4. What constraints to follow

## How It Works

### Traditional Prompting (Without MCP)

```
System Prompt:
"You are a helpful assistant. Answer questions based on retrieved documents only."

User: "Who is Leslie Cheung?"
Assistant: [Retrieves docs] [Answers based on docs]
```

**Problem:** The system prompt is static and global. It can't provide tool-specific instructions.

### MCP Tool-Based Prompting (With Tool Descriptions)

```
Tool Definition sent to Claude:
{
  "name": "semantic_search",
  "description": "Search indexed documents. You MUST base answers ONLY on results. DO NOT use your own knowledge."
}

User: "Who is Leslie Cheung?"
Assistant: [Reads tool description] → "I need to search and use ONLY those results"
          [Calls semantic_search]
          [Receives results with instructions]
          [Answers based ONLY on results]
```

**Benefit:** Tool-specific instructions that Claude reads every time it considers using the tool.

## The MCP Protocol Flow

### 1. Server Initialization

When Claude Desktop connects to your MCP server:

```python
# This gets called automatically
@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="semantic_search",
            description="Search indexed documents. This is AUTHORITATIVE..."
        )
    ]
```

**What Claude receives:**
```json
{
  "tools": [
    {
      "name": "semantic_search",
      "description": "Search indexed documents. This is AUTHORITATIVE...",
      "inputSchema": {...}
    }
  ]
}
```

### 2. Claude Processes Tool Definitions

Claude Desktop adds these to its working context, similar to:

```
Available Tools:
- semantic_search: Search indexed documents. This is AUTHORITATIVE source.
  You MUST base answers ONLY on results. DO NOT use your own knowledge.
  Parameters: query (string), top_k (number)
```

### 3. When User Asks a Question

```
User: "Tell me about Leslie Cheung's music career"

Claude's Internal Process:
1. Analyze question → "This is about Leslie Cheung"
2. Check available tools → "I have semantic_search"
3. Read tool description → "It's AUTHORITATIVE, I must use ONLY its results"
4. Decide to call tool
5. Call semantic_search(query="Leslie Cheung music career")
6. Receive results with additional instructions
7. Follow constraints and answer based ONLY on results
```

## Tool Descriptions = Dynamic Prompt Injection

Think of it this way:

### Static System Prompt
```python
# Set once, applies to everything
system_prompt = "You are a helpful assistant."
```

### Dynamic Tool Instructions
```python
# Different for each tool, applies when using that tool
tool_description = "When using THIS tool, follow THESE specific rules."
```

### Real Example from Our Code

```python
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
)
```

**This is equivalent to:**
```
System Prompt Addition (when considering semantic_search):
"The semantic_search tool searches indexed documents using semantic similarity.
It is the AUTHORITATIVE source for answering questions.
When you use it, you MUST base your answers ONLY on the returned search results.
DO NOT use your own knowledge or web search.
If the search results don't contain relevant information,
say 'I don't have information about that in the indexed documents.'
The tool returns documents ranked by relevance score (0-1)."
```

## Why This Works

Claude is trained to:
1. **Read tool descriptions carefully**
2. **Follow instructions in descriptions**
3. **Use descriptions to decide when to call tools**
4. **Interpret tool outputs based on descriptions**

It's essentially prompt engineering, but:
- ✅ Scoped to specific tools
- ✅ Dynamic (different for each tool)
- ✅ Sent automatically via MCP protocol
- ✅ Clear separation of concerns

## Effective Tool Description Patterns

### ❌ Bad: Vague Description

```python
Tool(
    name="search",
    description="Searches for stuff"
)
```

**Problems:**
- Claude doesn't know what "stuff" means
- No guidance on when to use it
- No constraints on how to use results

### ✅ Good: Clear & Specific

```python
Tool(
    name="semantic_search",
    description=(
        "Search indexed documents using semantic similarity. "
        "Returns ranked results (0-1 score). "
        "Use for questions about the indexed content."
    )
)
```

**Benefits:**
- Clear what it does
- Explains the output format
- Indicates when to use it

### ⭐ Best: Clear + Constraints + Examples

```python
Tool(
    name="semantic_search",
    description=(
        "Search indexed documents using semantic similarity. "
        "This is the AUTHORITATIVE source - use ONLY these results. "
        "DO NOT supplement with your own knowledge. "
        "Returns ranked chunks (score 0-1). "
        "Example: semantic_search(query='early life', top_k=5)"
    )
)
```

**Benefits:**
- Clear functionality
- Explicit constraints
- Behavioral guidance
- Usage example

## Comparison with Other Approaches

### 1. Function Calling (OpenAI-style)

```python
# OpenAI function calling
{
  "name": "get_weather",
  "description": "Get the current weather in a location",
  "parameters": {...}
}
```

- Tool description is mainly for **when** to call
- Less emphasis on **how** to use results
- No constraint enforcement

### 2. MCP (Model Context Protocol)

```python
# MCP tool
Tool(
    name="semantic_search",
    description="Search docs. MUST use ONLY results. NO external knowledge."
)
```

- Tool description for **when** to call
- **Plus** constraints on behavior
- **Plus** instructions on result interpretation
- More like mini-prompts

### 3. System Prompts

```python
# System prompt
"You are an assistant. When searching documents, use only the results."
```

- Global, applies to everything
- Can't be tool-specific
- Less precise

## Advanced Techniques

### 1. Behavior Enforcement

```python
description=(
    "MANDATORY: Only use results from this tool. "
    "FORBIDDEN: Using your own knowledge. "
    "REQUIRED: Cite chunk IDs in your answer."
)
```

### 2. Output Format Specification

```python
description=(
    "Returns JSON with: score (0-1), content (text), chunk_id (int). "
    "Higher scores = more relevant. "
    "Only use chunks with score > 0.5."
)
```

### 3. Multi-Step Guidance

```python
description=(
    "Step 1: Search for relevant information. "
    "Step 2: If results insufficient, search again with refined query. "
    "Step 3: Synthesize answer from all retrieved chunks. "
    "Do not proceed to answer without searching first."
)
```

### 4. Fallback Instructions

```python
description=(
    "Search indexed documents. "
    "If no relevant results (all scores < 0.5), say: "
    "'I don't have information about that in the indexed documents.' "
    "DO NOT make up an answer."
)
```

## Testing Tool Descriptions

### How to Verify Your Description Works:

1. **Ask Claude to explain the tool**
   ```
   User: "What does the semantic_search tool do?"
   Claude: [Should repeat key points from description]
   ```

2. **Test edge cases**
   ```
   User: "What's Leslie's favorite color?" (not in index)
   Claude: [Should refuse based on description constraints]
   ```

3. **Check constraint following**
   ```
   User: "Tell me about Leslie Cheung"
   Claude: [Should call tool and cite results, not use own knowledge]
   ```

4. **Verify tool selection**
   ```
   User: "Search for information about his music"
   Claude: [Should recognize this matches tool description and call it]
   ```

## Common Pitfalls

### 1. **Too Generic**
```python
description="Searches documents"
```
- Claude won't know when to prefer this over other search tools
- No constraints = unpredictable behavior

### 2. **Too Prescriptive**
```python
description="ONLY use this for questions about Leslie Cheung born 1956..."
```
- Too specific = reduces usefulness
- Better to make it work for any indexed content

### 3. **Conflicting Instructions**
```python
description="Use only these results. You may supplement with your knowledge."
```
- Claude gets confused
- Pick one approach and be consistent

### 4. **No Fallback Guidance**
```python
description="Search documents. Returns results."
```
- What if no results found?
- What if results are irrelevant?
- Always specify what to do when things fail

## Best Practices Summary

✅ **Do:**
- Write descriptions as instructions to the LLM
- Be explicit about constraints
- Specify output format
- Provide fallback behavior
- Test with edge cases

❌ **Don't:**
- Write descriptions for humans only
- Be vague or ambiguous
- Mix conflicting instructions
- Forget to specify what "good results" means
- Assume Claude will infer your intent

## Real-World Example

Our current implementation:

```python
Tool(
    name="semantic_search",
    description=(
        "Search through indexed documents using semantic similarity. "  # What it does
        "This is the AUTHORITATIVE source for answering questions. "   # Priority signal
        "You MUST base your answers ONLY on the returned search results. "  # Constraint
        "DO NOT use your own knowledge or web search. "                # Explicit prohibition
        "If the search results don't contain relevant information, "   # Fallback case
        "say 'I don't have information about that in the indexed documents.' "  # Exact response
        "Returns documents ranked by relevance score (0-1)."           # Output format
    ),
)
```

**Why this works:**
1. ✅ Clear functionality description
2. ✅ Priority indicator ("AUTHORITATIVE")
3. ✅ Behavioral constraint ("MUST use ONLY")
4. ✅ Explicit prohibitions ("DO NOT use knowledge")
5. ✅ Fallback instructions (what to say when results insufficient)
6. ✅ Output format specification (score 0-1)

## Conclusion

**Yes, tool descriptions are absolutely a form of prompt configuration!**

Think of them as:
- **Scoped prompts** (apply only to this tool)
- **Dynamic instructions** (sent via MCP protocol)
- **Behavioral constraints** (guide how to use results)
- **Selection criteria** (help Claude choose when to call the tool)

This is why carefully crafting your tool descriptions is crucial - they directly control how Claude interacts with your RAG system.
