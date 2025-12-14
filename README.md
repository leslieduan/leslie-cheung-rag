# Semantic Search Engine

A personal semantic search system built with sentence transformers for searching through notes, documentation, and blog posts using natural language queries.

## Installation

### Option 1: Using uv (Recommended - Fast! ⚡)
```bash
# Install uv if you don't have it
# curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment with uv
uv venv

# Activate it
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies with uv (much faster than pip)
uv pip install -r requirements.txt

# Or install as editable package
uv pip install -e .

# With optional MCP server support
uv pip install -e ".[mcp]"

# With development tools
uv pip install -e ".[dev]"
```

### Option 2: Using pip
```bash
# Create virtual environment
python -m venv .venv

# Activate it
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

```bash
# Index a document
python scripts/index.py data/alice.txt

# Search interactively
python scripts/search_cli.py

# Or search with a single query
python scripts/search_cli.py "white rabbit pocket watch"
```

## Documentation

See the [full documentation](docs/README.md) for:
- Features and usage guide
- How it works (embeddings, chunking, search)
- Project structure
- Development guide
- MCP server setup for agentic RAG

## Project Structure

```
.
├── src/semantic_search/    # Core library modules
├── scripts/                # Command-line tools
├── docs/                   # Documentation
├── data/                   # Input documents
├── .cache/                 # Generated indexes (gitignored)
└── tests/                  # Tests (future)
```

## Requirements

- Python 3.9+
- sentence-transformers
- numpy

See `requirements.txt` or `pyproject.toml` for full dependency list.

## License

MIT
