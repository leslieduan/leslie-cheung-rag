# Leslie Cheung RAG System

A semantic search and RAG system for multi-source Leslie Cheung knowledge (Wikipedia + biography PDFs). Features structure-based markdown chunking with overlap, pluggable embedding providers, cross-encoder reranking for better precision, and MCP server integration for agentic workflows.

## Features

- 🧠 **Structure-Based Chunking** - Uses markdown heading hierarchy as natural boundaries with 50-word overlap
- 📚 **Multi-Source RAG** - Combines Wikipedia articles and PDF books in a single searchable collection
- 🔍 **Natural Language Search** - Query content conversationally with semantic similarity
- 🎯 **Pluggable Embedding Models** - Swap between SentenceTransformers, OpenAI, or custom providers
- ⚡ **Cross-Encoder Reranking** - Improves precision with MS MARCO models (enabled by default)
- 📐 **Multiple Dimensions** - Support from 384-dim (fast) to 3072-dim (best quality)
- 🚀 **Fast Installation** - Uses uv for 10-100x faster package installation
- 🤖 **MCP Server** - Integrates with Claude Desktop for agentic RAG
- 🔧 **Single Source of Truth** - All defaults in constants.py for easy configuration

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

### 1. Process Source Documents

```bash
# Process Wikipedia article to markdown
python scripts/wiki_text_process.py
# Creates: data/Leslie_Cheung_wiki_cleaned.md

# Process PDF biography to markdown
python scripts/pdf_text_process.py
# Creates: data/leslie_cheung_bio_cleaned.md
```

### 2. Index with Structure-Based Chunking

```bash
# Index using default files from constants (Wikipedia + PDF)
semantic-index

# Or specify custom files via JSON
semantic-index --files '{"files":[{"path":"data/custom.md","source_type":"pdf","source_url":"..."}]}'

# Or with custom chunking parameters
semantic-index --words 400 --max-words 600 --overlap-words 50
```

### 3. Search

```bash
# Interactive search
semantic-search

# Or use in Python
python -c "
from semantic_search import QueryOrchestrator
orchestrator = QueryOrchestrator(collection_name='leslie_knowledge', chroma_db_path='.chroma')
orchestrator.load()
results = orchestrator.query('Who is Leslie Cheung?', top_k=3)
print(results)
"
```

## How Structure-Based Chunking Works

Uses markdown heading hierarchy instead of fixed-size or ML-based chunking:

1. **Splits by markdown headings** - Uses `# through ######` as primary boundaries
2. **Preserves small sections** - Keeps sections under 600 words intact
3. **Splits large sections** - Divides sections over 600 words by paragraph breaks
4. **Merges tiny sections** - Combines sections under 50 words with adjacent ones
5. **Adds 50-word overlap** - Includes last 50 words of previous chunk for context continuity
6. **Maintains metadata** - Tracks section names, word counts, source type, source URL, and chunk indices

**Result**: Chunks align with document structure, keeping related content together while preserving context across boundaries for better retrieval quality.

## Documentation

This README provides a quick start guide and overview. For comprehensive documentation:

- **[Full Documentation](docs/README.md)** - Complete guide with detailed API reference, architecture, and advanced usage
- [Installation Guide](docs/INSTALLATION.md) - Detailed installation with uv
- [Claude Desktop Setup](docs/CLAUDE_DESKTOP_SETUP.md) - Integrate with Claude Desktop via MCP

## Project Structure

```text
.
├── src/semantic_search/      # Core library
│   ├── __init__.py           # Package exports
│   ├── constants.py          # Single source of truth for defaults
│   ├── models/               # Model providers
│   │   ├── __init__.py
│   │   ├── embeddings.py     # Embedding providers (SentenceTransformer, OpenAI)
│   │   └── rerankings.py     # Reranking providers (Cross-encoders)
│   ├── core/                 # Main processing components
│   │   ├── __init__.py
│   │   ├── chunker.py        # Structure-based markdown chunking
│   │   ├── indexer.py        # Multi-source document indexing
│   │   ├── searcher.py       # Semantic search
│   │   ├── reranker.py       # Reranking logic
│   │   └── orchestrator.py   # Query orchestration layer
│   └── interfaces/           # External interfaces
│       ├── __init__.py
│       ├── cli.py            # CLI commands
│       └── mcp_server.py     # MCP server for Claude Desktop
├── scripts/                   # Utility scripts
│   ├── wiki_text_process.py  # Wikipedia fetcher & markdown converter
│   └── pdf_text_process.py   # PDF to markdown converter (using pymupdf4llm)
├── data/                      # Processed markdown files
│   ├── Leslie_Cheung_wiki_cleaned.md
│   ├── leslie_cheung_bio_cleaned.md
├── .chroma/                   # ChromaDB vector store (gitignored)
└── docs/                      # Documentation
```

## CLI Commands

After installation, you get two commands:

### `semantic-index` - Index Documents

```bash
semantic-index                                  # Use default files from constants
semantic-index --files data/index_files.json    # Custom file list
semantic-index --words 400 --overlap-words 50   # Custom chunking parameters
```

**Options:**

- `--files` - Path to JSON file list or JSON string (default: uses DEFAULT_INDEX_FILES from constants)
- `--words, -w` - Target words per chunk (default: 400)
- `--max-words` - Maximum words before forcing split (default: 600)
- `--min-words` - Minimum words for valid chunk (default: 50)
- `--overlap-words` - Words to overlap between chunks (default: 50)
- `--batch-size, -b` - Embedding batch size for GPU/CPU memory control (default: 32)
- `--collection, -c` - Collection name (default: leslie_knowledge)
- `--chroma-db` - ChromaDB path (default: .chroma)
- `--append, -a` - Append to existing collection (default: overwrite)

**File List Format** (JSON):

```json
{
  "files": [
    {
      "path": "data/Leslie_Cheung_wiki_cleaned.md",
      "source_type": "wikipedia",
      "source_url": "https://en.wikipedia.org/wiki/Leslie_Cheung"
    },
    {
      "path": "data/leslie_cheung_bio_cleaned.md",
      "source_type": "pdf",
      "source_url": ""
    }
  ]
}
```

### `semantic-search` - Interactive Search

```bash
semantic-search                                        # Search default collection
semantic-search --top-k 10                             # Return more results
semantic-search --disable-reranking                    # Disable cross-encoder reranking
semantic-search --collection my_docs --chroma-db .db   # Search specific collection
```

**Options:**

- `--top-k, -k` - Number of results to return (default: 5)
- `--disable-reranking` - Disable cross-encoder reranking (enabled by default)
- `--collection, -c` - Collection name (default: leslie_knowledge)
- `--chroma-db` - ChromaDB path (default: .chroma)

## Python API

### Basic Usage

```python
from semantic_search import QueryOrchestrator

# Create orchestrator
# Embedding model is automatically loaded from ChromaDB metadata
# (matches the model used during indexing)
orchestrator = QueryOrchestrator(
    collection_name="leslie_knowledge",
    chroma_db_path=".chroma"
)
orchestrator.load()

# Search with reranking (enabled by default)
result = orchestrator.query("Who is Leslie Cheung?", top_k=5)

# Display results
print(orchestrator.format_results(result["query"], result["results"]))

# Disable reranking if needed
result = orchestrator.query("Who is Leslie Cheung?", top_k=5, enable_reranking=False)
```

### Using Different Embedding Models

**Important**: The embedding model is set once during indexing and stored in ChromaDB metadata. The orchestrator automatically loads this model during search to ensure consistency. To use a different embedding model, you must re-index your documents.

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
    model_name=SentenceTransformerModels.BGE_LARGE_EN_V1_5,
    batch_size=16  # Smaller batch for larger models to control GPU/CPU memory
)

# Option 2: Use OpenAI embeddings (1536 or 3072 dimensions)
# provider = OpenAIEmbeddingProvider(
#     model_name="text-embedding-3-small",
#     api_key="sk-...",
#     batch_size=100  # OpenAI can handle larger batches
# )

# Index with chosen provider - model is saved to ChromaDB metadata
indexer = DocumentIndexer(
    embedding_provider=provider,
    target_words=400,
    max_words=600,
    min_words=50,
    overlap_words=50
)

# Using default files from constants
from semantic_search.constants import DEFAULT_INDEX_FILES

indexer.index_document(
    files=DEFAULT_INDEX_FILES["files"],
    collection_name="leslie_knowledge",
    chroma_db_path=".chroma"
)

# Search - embedding model is automatically loaded from ChromaDB metadata
# No need to specify embedding_provider!
orchestrator = QueryOrchestrator(
    collection_name="leslie_knowledge",
    chroma_db_path=".chroma"
)
orchestrator.load()  # This loads BGE-large automatically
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

### Using Different Reranking Models

Reranking improves search precision by using cross-encoder models to re-score the initial results. By default, the system uses `MS_MARCO_ELECTRA_BASE` for best quality.

```python
from semantic_search import (
    QueryOrchestrator,
    SentenceTransformerRerankingProvider,
    CrossEncoderModels,
)

# Option 1: Use default reranking (ELECTRA - best quality)
orchestrator = QueryOrchestrator(
    collection_name="leslie_knowledge",
    chroma_db_path=".chroma"
)
orchestrator.load()

# Option 2: Use faster reranking model
reranking_provider = SentenceTransformerRerankingProvider(
    model_name=CrossEncoderModels.MS_MARCO_MINILM_L6_V2,  # Faster, still good quality
    batch_size=32
)

orchestrator = QueryOrchestrator(
    collection_name="leslie_knowledge",
    chroma_db_path=".chroma",
    reranking_provider=reranking_provider
)
orchestrator.load()

# Search with reranking
result = orchestrator.query(
    "Who is Leslie Cheung?",
    top_k=5,
    enable_reranking=True,
    rerank_multiplier=5  # Fetch 5x more candidates before reranking
)
```

**Available Cross-Encoder Models:**

```python
from semantic_search import CrossEncoderModels

# Fast models
CrossEncoderModels.MS_MARCO_MINILM_L2_V2   # 2 layers, fastest
CrossEncoderModels.MS_MARCO_MINILM_L4_V2   # 4 layers, fast
CrossEncoderModels.MS_MARCO_MINILM_L6_V2   # 6 layers, balanced

# High-quality models
CrossEncoderModels.MS_MARCO_MINILM_L12_V2  # 12 layers, very good
CrossEncoderModels.MS_MARCO_ELECTRA_BASE   # Best quality (default)

# Multilingual
CrossEncoderModels.MMARCO_MINILM_L12_V2    # Multilingual support
```

**Reranking Parameters:**

- `enable_reranking`: Enable/disable reranking (default: `True`)
- `rerank_multiplier`: How many initial candidates to fetch (default: `5`)
  - Initial fetch = `top_k * rerank_multiplier`
  - Example: `top_k=5, rerank_multiplier=5` → fetches 25 candidates, reranks to top 5
  - Higher values give more candidates but increase computation time

## MCP Server (Claude Desktop Integration)

The MCP server exposes semantic search to LLMs for agentic RAG:

```bash
# 1. Install with MCP support
uv pip install -e ".[mcp]"

# 2. Configure Claude Desktop
# Edit ~/Library/Application Support/Claude/claude_desktop_config.json
{
  "mcpServers": {
    "leslie-knowledge": {
      "command": "/path/to/.venv/bin/python",
      "args": ["-m", "semantic_search.mcp_server"],
      "cwd": "/path/to/project"
    }
  }
}

# 3. Restart Claude Desktop
```

See [CLAUDE_DESKTOP_SETUP.md](docs/CLAUDE_DESKTOP_SETUP.md) for details.

## Configuration

All defaults are centralized in `src/semantic_search/constants.py`:

```python
# ChromaDB defaults
DEFAULT_COLLECTION_NAME = "leslie_knowledge"
DEFAULT_CHROMA_DB_PATH = ".chroma"

# Chunking defaults
DEFAULT_TARGET_WORDS = 400
DEFAULT_MAX_WORDS = 600
DEFAULT_MIN_WORDS = 50
DEFAULT_OVERLAP_WORDS = 50  # Words to overlap between consecutive chunks

# Default files configuration
DEFAULT_INDEX_FILES = {
    "files": [
        {
            "path": "data/Leslie_Cheung_wiki_cleaned.md",
            "source_type": "wikipedia",
            "source_url": "https://en.wikipedia.org/wiki/Leslie_Cheung"
        },
        {
            "path": "data/leslie_cheung_bio_cleaned.md",
            "source_type": "pdf",
            "source_url": ""
        }
    ]
}
```

**Note**: Batch sizes are now configured per embedding provider:

- `SentenceTransformerProvider(batch_size=32)` - Default for local models
- `OpenAIEmbeddingProvider(batch_size=100)` - Default for API models

Change these values in one place to affect the entire system.

## Requirements

- Python 3.10+
- **Core Dependencies:**
  - numpy (vector operations)
  - chromadb (vector database with HNSW indexing)
  - sentence-transformers (local embedding models)
  - pymupdf4llm (PDF to markdown conversion)
  - mwparserfromhell (Wikipedia parsing)
- **Optional Dependencies:**
  - mcp (for Claude Desktop integration)
  - openai (for OpenAI embedding provider)

See `pyproject.toml` for full dependency list.

## License

MIT
