# Wikipedia Semantic Search

A semantic search engine for Wikipedia articles using sentence transformers and semantic chunking. Search through Wikipedia content using natural language queries with intelligent topic-based chunking.

## Features

- 🧠 **Semantic Chunking** - Automatically detects topic boundaries using sentence similarity
- 🔍 **Natural Language Search** - Query Wikipedia content conversationally
- 🚀 **Fast Installation** - Uses uv for 10-100x faster package installation
- 🤖 **MCP Server** - Integrates with Claude Desktop for agentic RAG
- 📊 **Wikipedia Processing** - Fetches and cleans Wikipedia articles automatically

## Installation

### Quick Start (Recommended)

```bash
# Install uv (10-100x faster than pip)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment
uv venv

# Activate it
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install with MCP server support
uv pip install -e ".[mcp]"
```

### Alternative: Using pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[mcp]"
```

See [INSTALLATION.md](docs/INSTALLATION.md) for detailed installation options.

## Quick Start

### 1. Fetch Wikipedia Article

```bash
# Fetches and cleans Leslie Cheung Wikipedia page
python scripts/wiki_text_process.py
# Creates: data/Leslie_Cheung_cleaned.txt
```

### 2. Index with Semantic Chunking

```bash
# Index using semantic chunking (detects topic boundaries)
semantic-index

# Or with custom options
semantic-index --words 400 --threshold 0.5
```

### 3. Search

```bash
# Interactive search
semantic-search

# Or use in Python
python -c "
from semantic_search import SemanticSearcher
searcher = SemanticSearcher('.cache/leslie_cheung_index.pkl')
searcher.load()
results = searcher.search('Who is Leslie Cheung?', top_k=3)
print(results)
"
```

## How Semantic Chunking Works

Unlike traditional fixed-size chunking, semantic chunking detects topic boundaries:

1. **Splits Wikipedia sections** - Parses `===` markers
2. **Embeds sentences** - Converts each sentence to a 384-dim vector
3. **Calculates similarity** - Measures how related adjacent sentences are
4. **Creates boundaries** - Splits when similarity drops below threshold (0.5)
5. **Respects size limits** - Enforces min (50 words) and max (600 words) constraints

**Result**: Chunks align with topic boundaries, keeping related content together for better retrieval quality.

## Documentation

- [Installation Guide](docs/INSTALLATION.md) - Detailed installation with uv
- [MCP Server Setup](docs/MCP_SETUP.md) - Integrate with Claude Desktop
- [Project Structure](docs/STRUCTURE.md) - Codebase organization
- [Full Documentation](docs/README.md) - Complete guide

## Project Structure

```
.
├── src/semantic_search/      # Core library
│   ├── __init__.py
│   ├── chunker.py           # Semantic chunking logic
│   ├── indexer.py           # Document indexing
│   ├── searcher.py          # Semantic search
│   ├── mcp_server.py        # MCP server for Claude Desktop
│   └── cli.py               # CLI commands
├── scripts/                  # Utility scripts
│   ├── wiki_text_process.py # Wikipedia fetcher & cleaner
│   ├── index.py             # Legacy indexing script
│   └── search_cli.py        # Legacy search script
├── data/                     # Wikipedia cleaned text
├── .cache/                   # Generated indexes (gitignored)
└── docs/                     # Documentation
```

## CLI Commands

After installation, you get two commands:

### `semantic-index` - Index Wikipedia articles

```bash
semantic-index                           # Index default file
semantic-index path/to/article.txt       # Index specific file
semantic-index --words 400 --threshold 0.5  # Custom parameters
```

**Options:**
- `--words, -w` - Target words per chunk (default: 400)
- `--threshold, -t` - Similarity threshold (default: 0.5, lower = more splits)
- `--batch-size, -b` - Embedding batch size (default: 32)
- `--output, -o` - Output index file

### `semantic-search` - Interactive search

```bash
semantic-search                          # Search default index
semantic-search --top-k 10               # Return more results
semantic-search --index path/to/index.pkl  # Search specific index
```

## Python API

```python
from semantic_search import DocumentIndexer, SemanticSearcher

# Index a Wikipedia article
indexer = DocumentIndexer(
    target_words=400,
    similarity_threshold=0.5
)
indexer.index_document(
    "data/Leslie_Cheung_cleaned.txt",
    ".cache/leslie_cheung_index.pkl"
)

# Search
searcher = SemanticSearcher(".cache/leslie_cheung_index.pkl")
searcher.load()
results = searcher.search("Who is Leslie Cheung?", top_k=5)

# Display results
for chunk, score in results:
    print(f"Score: {score:.3f}")
    print(f"Section: {chunk['metadata']['chapter']}")
    print(chunk['content'][:200])
    print()
```

## MCP Server (Claude Desktop Integration)

The MCP server exposes semantic search to LLMs for agentic RAG:

```bash
# 1. Install with MCP support
uv pip install -e ".[mcp]"

# 2. Configure Claude Desktop
# Edit ~/Library/Application Support/Claude/claude_desktop_config.json
{
  "mcpServers": {
    "semantic-search": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "semantic_search.mcp_server"],
      "cwd": "/path/to/project"
    }
  }
}

# 3. Restart Claude Desktop
```

See [MCP_SETUP.md](docs/MCP_SETUP.md) for details.

## Requirements

- Python 3.9+
- sentence-transformers (embeddings)
- numpy (vector operations)
- mcp (optional, for Claude Desktop integration)
- mwparserfromhell (Wikipedia parsing)
- requests (Wikipedia fetching)

See `pyproject.toml` for full dependency list.

## License

MIT
