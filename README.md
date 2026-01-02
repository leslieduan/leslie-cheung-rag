# Wikipedia Semantic Search

A semantic search engine for Wikipedia articles with pluggable embedding providers. Search through Wikipedia content using natural language queries with structure-based chunking that respects Wikipedia's natural organization.

## Features

- 🧠 **Structure-Based Chunking** - Uses Wikipedia sections and paragraphs as natural boundaries
- 🔍 **Natural Language Search** - Query Wikipedia content conversationally
- 🎯 **Pluggable Embedding Models** - Swap between SentenceTransformers, OpenAI, or custom providers
- 📐 **Multiple Dimensions** - Support from 384-dim (fast) to 3072-dim (best quality)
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

### 2. Index with Structure-Based Chunking

```bash
# Index using structure-based chunking
semantic-index

# Or with custom options
semantic-index --words 400 --max-words 600 --min-words 50
```

### 3. Search

```bash
# Interactive search
semantic-search

# Or use in Python
python -c "
from semantic_search import SemanticSearcher
searcher = SemanticSearcher(collection_name='wikipedia', chroma_db_path='.chroma')
searcher.load()
results = searcher.search('Who is Leslie Cheung?', top_k=3)
print(results)
"
```

## How Structure-Based Chunking Works

Uses Wikipedia's natural organization instead of fixed-size or ML-based chunking:

1. **Splits Wikipedia sections** - Uses `===` section markers as primary boundaries
2. **Preserves small sections** - Keeps sections under 600 words intact
3. **Splits large sections** - Divides sections over 600 words by paragraph breaks
4. **Merges tiny sections** - Combines sections under 50 words with adjacent ones
5. **Maintains metadata** - Tracks section names, word counts, and chunk indices

**Result**: Chunks align with Wikipedia's natural organization, keeping related content together for better retrieval quality.

## Documentation

This README provides a quick start guide and overview. For comprehensive documentation:

- **[Full Documentation](docs/README.md)** - Complete guide with detailed API reference, architecture, and advanced usage
- [Installation Guide](docs/INSTALLATION.md) - Detailed installation with uv
- [Claude Desktop Setup](docs/CLAUDE_DESKTOP_SETUP.md) - Integrate with Claude Desktop via MCP

**Why two README files?**
- **Main README.md** (this file) - Quick start, overview, and common usage patterns
- **docs/README.md** - Full documentation with API reference, architecture details, and advanced topics

## Project Structure

```
.
├── src/semantic_search/      # Core library
│   ├── __init__.py
│   ├── embeddings.py        # Embedding providers (SentenceTransformer, OpenAI)
│   ├── chunker.py           # Structure-based chunking logic
│   ├── indexer.py           # Document indexing
│   ├── searcher.py          # Semantic search
│   ├── orchestrator.py      # Query orchestration layer
│   ├── mcp_server.py        # MCP server for Claude Desktop
│   └── cli.py               # CLI commands
├── scripts/                  # Utility scripts
│   ├── wiki_text_process.py # Wikipedia fetcher & cleaner
│   ├── index.py             # Legacy indexing script
│   └── search_cli.py        # Legacy search script
├── data/                     # Wikipedia cleaned text
├── .chroma/                  # ChromaDB vector store (gitignored)
└── docs/                     # Documentation
```

## CLI Commands

After installation, you get two commands:

### `semantic-index` - Index Wikipedia articles

```bash
semantic-index                              # Index default file
semantic-index path/to/article.txt          # Index specific file
semantic-index --words 400 --max-words 600  # Custom parameters
```

**Options:**
- `--words, -w` - Target words per chunk (default: 400)
- `--max-words` - Maximum words before forcing split (default: 600)
- `--min-words` - Minimum words for valid chunk (default: 50)
- `--batch-size, -b` - Embedding batch size (default: 32)
- `--output, -o` - Output index file

### `semantic-search` - Interactive search

```bash
semantic-search                                        # Search default collection
semantic-search --top-k 10                            # Return more results
semantic-search --collection my_docs --chroma-db .db  # Search specific collection
```

## Alternative Usage Methods

### Direct Module Execution

You can run the CLI module directly without using the installed commands:

```bash
# Index
python -m semantic_search.cli

# Search
python -m semantic_search.cli search
```

### MCP Server Direct Execution

Run as an MCP server for Claude Desktop integration:

```bash
python -m semantic_search.mcp_server
```

See [CLAUDE_DESKTOP_SETUP.md](docs/CLAUDE_DESKTOP_SETUP.md) for MCP server configuration details.

## Python API

### Basic Usage (Default Model)

```python
from semantic_search import QueryOrchestrator

# Create orchestrator (uses default all-MiniLM-L6-v2 model)
orchestrator = QueryOrchestrator(
    collection_name="wikipedia",
    chroma_db_path=".chroma"
)
orchestrator.load()

# Search
result = orchestrator.query("Who is Leslie Cheung?", top_k=5)

# Display results
print(orchestrator.format_results(result["query"], result["results"]))
```

### Using Different Embedding Models

```python
from semantic_search import (
    DocumentIndexer,
    QueryOrchestrator,
    SentenceTransformerProvider,
    SentenceTransformerModels,
    OpenAIEmbeddingProvider,
)

# Option 1: Use BGE-large for best quality (1024 dimensions)
provider = SentenceTransformerProvider(
    model_name=SentenceTransformerModels.BGE_LARGE_EN_V1_5
)

# Option 2: Use OpenAI embeddings (1536 or 3072 dimensions)
# provider = OpenAIEmbeddingProvider(
#     model_name="text-embedding-3-small",
#     api_key="sk-..."
# )

# Index with chosen provider
indexer = DocumentIndexer(
    embedding_provider=provider,
    target_words=400,
    max_words=600,
    min_words=50,
    batch_size=16  # Smaller batch for larger models
)
indexer.index_document(
    "data/Leslie_Cheung_cleaned.txt",
    collection_name="wikipedia",
    chroma_db_path=".chroma"
)

# Search with same provider
orchestrator = QueryOrchestrator(
    collection_name="wikipedia",
    chroma_db_path=".chroma",
    embedding_provider=provider
)
orchestrator.load()
results = orchestrator.query("Who is Leslie Cheung?", top_k=5)
```

### Available Models

```python
from semantic_search import SentenceTransformerModels

# Fast models (384 dims)
SentenceTransformerModels.ALL_MINILM_L6_V2      # Fastest, default
SentenceTransformerModels.BGE_SMALL_EN_V1_5     # SOTA quality

# Balanced models (768 dims)
SentenceTransformerModels.ALL_MPNET_BASE_V2     # Good quality
SentenceTransformerModels.BGE_BASE_EN_V1_5      # Better quality

# Best quality (1024 dims)
SentenceTransformerModels.BGE_LARGE_EN_V1_5     # Best accuracy

# Get model info
info = SentenceTransformerModels.get_info(
    SentenceTransformerModels.BGE_LARGE_EN_V1_5
)
print(f"Dimensions: {info['dims']}, Quality: {info['quality']}")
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

See [CLAUDE_DESKTOP_SETUP.md](docs/CLAUDE_DESKTOP_SETUP.md) for details.

## Requirements

- Python 3.9+
- **Core Dependencies:**
  - numpy (vector operations)
  - chromadb (vector database with HNSW indexing)
  - sentence-transformers (local embedding models)
- **Optional Dependencies:**
  - mcp (for Claude Desktop integration)
  - openai (for OpenAI embedding provider)
- **Wikipedia Processing:**
  - mwparserfromhell (Wikipedia parsing)
  - requests (Wikipedia fetching)

See `pyproject.toml` for full dependency list.

## License

MIT
