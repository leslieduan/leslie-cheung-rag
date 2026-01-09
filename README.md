# Leslie Cheung RAG System

A semantic search and RAG system for multi-source Leslie Cheung knowledge (Wikipedia + biography PDFs). Features structure-based markdown chunking with overlap, pluggable providers via repository pattern, simple factory functions, cross-encoder reranking for better precision, and fast MCP server with lazy loading for agentic workflows with Claude Desktop.

## Features

- 🧠 **Structure-Based Chunking** - Uses markdown heading hierarchy as natural boundaries with 50-word overlap
- 📚 **Multi-Source RAG** - Combines Wikipedia articles and PDF books in a single searchable collection
- 🔍 **Multiple Search Strategies** - Semantic (vector), keyword (BM25), or hybrid search with score fusion
- 🎯 **Pluggable Providers** - Repository pattern for vector databases (ChromaDB, easy to extend)
- 🏭 **Simple Factory Functions** - Easy-to-use API with `create_orchestrator()`
- ⚡ **Cross-Encoder Reranking** - Improves precision with MS MARCO models (enabled by default)
- 📊 **Score Documentation** - Clear explanation of cosine similarity vs cross-encoder logits
- 📐 **Multiple Dimensions** - Support from 384-dim (fast) to 3072-dim (best quality)
- 🚀 **Fast Installation** - Uses uv for 10-100x faster package installation
- 🌐 **REST API Server** - FastAPI server with auto-generated OpenAPI docs (Swagger UI + ReDoc)
- 🤖 **MCP Server with Lazy Loading** - Fast startup (<1s) for Claude Desktop integration
- 🔧 **Single Source of Truth** - All defaults in constants.py for easy configuration

## Architecture

The system uses the Orchestrator pattern to coordinate all RAG operations, from data preprocessing to search:

```text
            ┌─────────────────────────────────────────┐
            │         RAW DATA SOURCES                │
            │                                         │
            │  ┌──────────────┐   ┌──────────────┐  │
            │  │  Wikipedia   │   │  PDF Books   │  │
            │  │  (HTML/API)  │   │ (Binary PDF) │  │
            │  └──────┬───────┘   └──────┬───────┘  │
            └─────────┼──────────────────┼──────────┘
                      │                  │
                      │  PREPROCESSING   │
                      │   (Manual setup) │
                      │                  │
              ┌───────▼────────┐  ┌──────▼───────┐
              │wiki_text_      │  │pdf_text_     │
              │ process.py     │  │ process.py   │
              │                │  │              │
              │- Fetch API     │  │- PDF → Text  │
              │- Parse HTML    │  │- pymupdf4llm │
              │- Clean markup  │  │- Clean fmt   │
              │- Extract text  │  │- Extract TOC │
              └───────┬────────┘  └──────┬───────┘
                      │                  │
                      └────────┬─────────┘
                               │
                     ┌─────────▼──────────┐
                     │  Markdown Files    │
                     │  (Structured ##)   │
                     └─────────┬──────────┘
                               │
    ╔══════════════════════════▼══════════════════════════════╗
    ║                    Orchestrator                         ║
    ║         (Single Entry Point - Coordinates All)          ║
    ╚═════════════════════════════════════════════════════════╝
                               │
             ┌─────────────────┴────────────────┐
             │                                  │
        INDEXING                           QUERYING
  (orchestrator.index())              (orchestrator.query())
             │                                  │
             ▼                                  │
   ┌──────────────────┐                        │
   │ DocumentChunker  │                        │
   │ - Split by ##    │                        │
   │ - 50-word overlap│                        │
   └────────┬─────────┘                        │
            │                                  │
            │ Chunks                           │
            │                                  │
      ┌─────┴─────┐                            │
      │           │                            │
      ▼           ▼                            ▼
┌──────────┐  ┌─────────┐            ┌────────────────┐
│Semantic  │  │  BM25   │            │Search Strategy │
│  Index   │  │  Index  │            │                │
│          │  │         │            │  ┌──────────┐  │
│- Embed   │  │- Term   │            │  │ Semantic │  │
│- ChromaDB│  │  freq   │            │  │ (Vector) │  │
│- HNSW    │  │- IDF    │            │  └─────┬────┘  │
└──────────┘  └─────────┘            │  ┌─────▼────┐  │
      │            │                 │  │ Keyword  │  │
      │            │                 │  │  (BM25)  │  │
      │            │                 │  └─────┬────┘  │
      │            │                 │  ┌─────▼────┐  │
      └────────────┼─────────────────┼─→│  Hybrid  │  │
                   │                 │  │(Fusion α)│  │
                   └─────────────────┼─→└─────┬────┘  │
                                     └────────┼────────┘
                                              │
                                              ▼
                                     ┌────────────────┐
                                     │   Reranker     │
                                     │ (Cross-encoder)│
                                     └────────┬───────┘
                                              │
                                              ▼
                                      ┌───────────────┐
                                      │    Results    │
                                      │    Ranked     │
                                      └───────────────┘
```

**Data Processing Pipeline:**

1. **Data Collection & Preprocessing** (Manual, one-time setup):
   - `wiki_text_process.py`: Fetches Wikipedia via API, parses HTML, cleans markup, converts to markdown
   - `pdf_text_process.py`: Converts PDF to markdown using pymupdf4llm, extracts TOC, cleans formatting
   - **Output**: Clean markdown files with heading structure (`#` through `######`)
   - **Strategy**: Preserve document structure for better chunking, normalize format across sources

2. **Indexing** (Automated via Orchestrator):
   - **DocumentChunker**: Splits markdown by heading hierarchy with 50-word overlap
   - **SemanticIndex**: Generates embeddings, stores vectors in ChromaDB (HNSW)
   - **BM25Index**: Builds keyword index with term frequencies and IDF scores

3. **Querying** (Runtime via Orchestrator):
   - **Strategy Selection**: Choose semantic, keyword, or hybrid
   - **Search Execution**: Query appropriate indexes
   - **Score Fusion**: Combine results if hybrid (weighted fusion)
   - **Reranking**: Apply cross-encoder for precision boost

**Key Components:**

- **Preprocessing Scripts**: Convert heterogeneous data sources to uniform markdown format
- **Orchestrator**: Coordinates all operations (indexing, searching, reranking)
- **SemanticIndex**: Vector-based semantic search using embeddings (ChromaDB + HNSW)
- **BM25Index**: Keyword-based search using Okapi BM25 algorithm
- **Hybrid Search**: Score fusion combining semantic and keyword results with α weighting
- **DocumentChunker**: Structure-based markdown chunking with heading hierarchy
- **Reranker**: Cross-encoder models for precision improvement

**Search Strategies:**
1. **Semantic** - Pure vector similarity (best for conceptual matches)
2. **Keyword** - BM25 term matching (best for exact terms/names)
3. **Hybrid** - Fused results (balanced, recommended for most use cases)

### Integration Patterns

The system supports three integration patterns for different use cases:

#### 1. Direct Python API (Core RAG)

The architecture diagram above shows the core RAG pipeline. Use this pattern for:
- Embedded search in Python applications
- Jupyter notebooks and scripts
- Custom integrations

```python
from semantic_search import create_orchestrator

orch = create_orchestrator()
orch.load()
result = orch.query("query", strategy="hybrid")
```

#### 2. Agentic RAG via MCP Server

For LLM agents (Claude Desktop) to actively query the knowledge base:

```text
┌─────────────────────────────────────────────────────┐
│              Claude Desktop (LLM)                   │
│  - Decides WHEN to search                           │
│  - Formulates queries based on conversation         │
│  - Uses results to answer questions                 │
└────────────────────┬────────────────────────────────┘
                     │ Model Context Protocol (MCP)
                     │ (JSON-RPC over stdio)
                     │
         ┌───────────▼──────────────────────────┐
         │     MCP Server                       │
         │  (mcp_server.py)                     │
         │                                      │
         │  - Lazy loading (fast startup)      │
         │  - Exposes semantic_search tool     │
         │  - Formats results for LLM          │
         └───────────┬──────────────────────────┘
                     │
         ┌───────────▼──────────────────────────┐
         │     Orchestrator                     │
         │  (create_orchestrator + load)        │
         │                                      │
         │  - Executes hybrid search            │
         │  - Applies reranking                 │
         │  - Returns ranked chunks             │
         └───────────┬──────────────────────────┘
                     │
         ┌───────────▼──────────────────────────┐
         │  Search Results                      │
         │  → Claude uses to answer questions   │
         └──────────────────────────────────────┘
```

**Agentic Workflow:**
1. User asks Claude: "What movies did Leslie appear in?"
2. Claude decides to use `semantic_search` tool
3. MCP server executes search, returns chunks
4. Claude synthesizes answer from chunks with citations

**Key Features:**
- **Lazy Loading**: Models load on first query (not startup) for instant MCP connection
- **Autonomous Search**: LLM decides when and what to search
- **Grounded Responses**: Answers based on retrieved documents

#### 3. REST API Server

For HTTP-based integrations (web apps, microservices, external systems):

```text
┌─────────────────────────────────────────────────────┐
│         External Clients                            │
│  - Web applications (React, Vue, etc.)              │
│  - Mobile apps (iOS, Android)                       │
│  - Other microservices                              │
│  - CLI tools (curl, httpie)                         │
└────────────────────┬────────────────────────────────┘
                     │ HTTP/REST
                     │ (JSON over HTTP)
                     │
         ┌───────────▼──────────────────────────┐
         │     FastAPI Server                   │
         │  (rest_api/)                         │
         │                                      │
         │  Endpoints:                          │
         │  - POST /search                      │
         │  - GET  /health                      │
         │                                      │
         │  - Lazy loading                      │
         │  - Pydantic validation               │
         │  - OpenAPI docs (Swagger/ReDoc)      │
         └───────────┬──────────────────────────┘
                     │
         ┌───────────▼──────────────────────────┐
         │     Orchestrator                     │
         │  (create_orchestrator + load)        │
         │                                      │
         │  - Executes selected strategy        │
         │  - Optional reranking                │
         │  - Returns ranked chunks             │
         └───────────┬──────────────────────────┘
                     │
         ┌───────────▼──────────────────────────┐
         │  JSON Response                       │
         │  {results: [...], metadata: {...}}   │
         └──────────────────────────────────────┘
```

**REST API Example:**
```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Leslie Cheung movies",
    "top_k": 5,
    "strategy": "hybrid",
    "enable_reranking": true
  }'
```

**Key Features:**
- **Lazy Loading**: Fast startup, models load on first request
- **Auto Documentation**: Swagger UI at `/docs`, ReDoc at `/redoc`
- **Standard HTTP**: Easy integration with any language/platform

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

# Or install with REST API support
uv pip install -e ".[api]"

# Or install both
uv pip install -e ".[mcp,api]"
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

# Or use in Python (using factory function)
python -c "
from semantic_search import create_orchestrator
orchestrator = create_orchestrator()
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

This README provides comprehensive coverage of the system including architecture, API reference, and usage examples. For specific topics:

- [Installation Guide](docs/INSTALLATION.md) - Detailed installation with uv
- [REST API Documentation](docs/REST_API.md) - HTTP REST API endpoints, usage examples, and OpenAPI docs
- [Claude Desktop Setup](docs/CLAUDE_DESKTOP_SETUP.md) - Integrate with Claude Desktop via MCP
- [Technical Notes](docs/NOTES.md) - Deep dives into search scores, imports, and implementation details

## Project Structure

```text
.
├── src/semantic_search/          # Core library
│   ├── __init__.py               # Package exports (includes create_orchestrator)
│   ├── constants.py              # Single source of truth for defaults
│   ├── models/                   # Provider abstractions
│   │   ├── __init__.py
│   │   ├── embeddings.py         # Embedding providers (SentenceTransformer, OpenAI)
│   │   └── rerankings.py         # Reranking providers (Cross-encoders)
│   ├── core/                     # Business logic layer
│   │   ├── __init__.py
│   │   ├── chunker.py            # Structure-based markdown chunking
│   │   ├── semantic.py           # Semantic search index (vector operations)
│   │   ├── bm25.py               # BM25 keyword search index
│   │   ├── reranker.py           # Reranking logic
│   │   ├── orchestrator.py       # Orchestrator (indexing & querying) + factory function
│   │   └── vector_repositories.py # Vector DB abstraction (Repository pattern)
│   ├── rest_api/                 # REST API server
│   │   ├── __init__.py
│   │   ├── main.py               # FastAPI app factory
│   │   ├── dependencies.py       # Shared dependencies (lazy loading)
│   │   ├── schemas/              # Pydantic request/response models
│   │   │   ├── requests.py
│   │   │   └── responses.py
│   │   └── routers/              # API endpoints
│   │       ├── health.py         # Health check endpoint
│   │       └── search.py         # Search endpoint
│   └── interfaces/               # External interfaces
│       ├── __init__.py
│       ├── cli.py                # CLI commands (semantic-index, semantic-search, semantic-api)
│       └── mcp_server.py         # MCP server with lazy loading
├── scripts/                       # Utility scripts
│   ├── wiki_text_process.py      # Wikipedia fetcher & markdown converter
│   └── pdf_text_process.py       # PDF to markdown converter (using pymupdf4llm)
├── data/                          # Processed markdown files
│   ├── Leslie_Cheung_wiki_cleaned.md
│   └── leslie_cheung_bio_cleaned.md
├── .chroma/                       # ChromaDB vector store (gitignored)
└── docs/                          # Documentation
    ├── README.md                  # Full documentation
    ├── INSTALLATION.md            # Installation guide
    ├── REST_API.md                # REST API documentation
    ├── CLAUDE_DESKTOP_SETUP.md    # MCP setup guide
    └── NOTES.md                   # Technical notes (imports, scores, etc.)
```

## CLI Commands

After installation, you get three commands:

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
# Default search (semantic + reranking)
semantic-search

# Use different search strategies
semantic-search --search-mode semantic                 # Vector similarity only
semantic-search --search-mode keyword                  # BM25 keyword search
semantic-search --search-mode hybrid                   # Fused semantic + keyword (best)

# Adjust results and reranking
semantic-search --top-k 10                             # Return more results
semantic-search --disable-reranking                    # Disable cross-encoder reranking

# Custom collection
semantic-search --collection my_docs --chroma-db .db
```

**Options:**

- `--search-mode` - Search strategy: `semantic` (vector), `keyword` (BM25), or `hybrid` (fused, default: semantic)
- `--top-k, -k` - Number of results to return (default: 5)
- `--disable-reranking` - Disable cross-encoder reranking (enabled by default)
- `--collection, -c` - Collection name (default: leslie_knowledge)
- `--chroma-db` - ChromaDB path (default: .chroma)

### `semantic-api` - Start REST API Server

```bash
# Basic usage
semantic-api

# Custom configuration
semantic-api --port 8000 --workers 4 --enable-cors

# With custom collection
semantic-api --collection-name my_docs --chroma-db-path /path/to/chroma
```

**Options:**

- `--host` - Host to bind (default: 0.0.0.0)
- `--port` - Port to bind (default: 8000)
- `--collection-name` - Collection name (default: leslie_knowledge)
- `--chroma-db-path` - ChromaDB path (default: .chroma)
- `--workers` - Number of worker processes (default: 1)
- `--enable-cors` - Enable CORS middleware

**Interactive Documentation:**

Once the server is running:
- **Swagger UI**: `http://localhost:8000/docs` - Interactive API testing
- **ReDoc**: `http://localhost:8000/redoc` - Clean API reference

See [REST_API.md](docs/REST_API.md) for detailed API documentation and usage examples.

## Python API

### Basic Usage (Simple Factory Function)

```python
from semantic_search import create_orchestrator

# Create orchestrator using factory function (recommended)
# Automatically:
# - Creates vector repository (ChromaDB)
# - Loads embedding model from collection metadata
# - Sets up reranking provider with default MS-MARCO model
orchestrator = create_orchestrator()
orchestrator.load()

# Search with reranking (enabled by default)
result = orchestrator.query("Who is Leslie Cheung?", top_k=5)

# Check score type
if result["reranking_used"]:
    print("Scores are cross-encoder logits (unbounded, typically -10 to +10)")
else:
    print("Scores are cosine similarities [0, 1]")

# Display results
print(orchestrator.format_results(result["query"], result["results"]))

# Disable reranking for faster search with normalized scores
result = orchestrator.query("Who is Leslie Cheung?", top_k=5, enable_reranking=False)
```

### Search Strategies

The system supports three search strategies:

```python
from semantic_search import create_orchestrator

orchestrator = create_orchestrator()
orchestrator.load()

# 1. Semantic search (vector similarity)
# Best for: Conceptual matches, paraphrases, meaning-based queries
result = orchestrator.query(
    "What are Leslie's achievements?",
    strategy="semantic",
    top_k=5
)

# 2. Keyword search (BM25)
# Best for: Exact terms, names, specific phrases
result = orchestrator.query(
    "Leslie Cheung filmography",
    strategy="keyword",
    top_k=5
)

# 3. Hybrid search (semantic + keyword fusion)
# Best for: Balanced results, recommended for most use cases
# Combines vector similarity + BM25 with score fusion
result = orchestrator.query(
    "Leslie Cheung movies and awards",
    strategy="hybrid",
    top_k=5
)
```

**When to use each strategy:**
- **Semantic**: "What films explored identity themes?" (conceptual, meaning-based)
- **Keyword**: "Shanghai Grand 1996" (exact title + year, specific terms)
- **Hybrid**: "Leslie Cheung romantic movies" (balanced - combines exact name matching with semantic concepts)

### Using Different Embedding Models

**Important**: The embedding model is set once during indexing and stored in ChromaDB metadata. The orchestrator automatically loads this model during search to ensure consistency. To use a different embedding model, you must re-index your documents.

```python
from semantic_search import create_orchestrator
from semantic_search.constants import DEFAULT_INDEX_FILES

# Index using default settings (recommended - uses BGE-large)
orchestrator = create_orchestrator(
    collection_name="leslie_knowledge",
    target_words=400,
    max_words=600,
    min_words=50,
    overlap_words=50,
    batch_size=16  # Adjust based on your GPU/CPU memory
)

# Index documents - model name is automatically saved to ChromaDB metadata
orchestrator.index(
    files=DEFAULT_INDEX_FILES["files"],
    append=False  # Overwrite existing collection
)

# Load for searching - embedding model is automatically loaded from ChromaDB metadata
orchestrator.load()
results = orchestrator.query("Who is Leslie Cheung?", top_k=5)

# For advanced use cases with custom models:
from semantic_search import (
    Orchestrator,
    create_vector_repository,
    SentenceTransformerProvider,
    SentenceTransformerModels,
    create_reranking_provider,
    CrossEncoderModels,
)

# Create custom embedding provider
embedding_provider = SentenceTransformerProvider(
    model_name=SentenceTransformerModels.BGE_LARGE_EN_V1_5,
    batch_size=16
)

# Create components
vector_repository = create_vector_repository("chromadb", db_path=".chroma")
reranking_provider = create_reranking_provider(
    "sentencetransformer",
    model_name=CrossEncoderModels.MS_MARCO_MINILM_L12_V2
)

# Create orchestrator with custom configuration
orchestrator = Orchestrator(
    vector_repository=vector_repository,
    reranking_provider=reranking_provider,
    embedding_provider=embedding_provider,
    collection_name="leslie_knowledge",
    target_words=400,
    max_words=600,
    min_words=50,
    overlap_words=50
)

# Index and search
orchestrator.index(files=DEFAULT_INDEX_FILES["files"])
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

### Using Different Reranking Models

Reranking improves search precision by using cross-encoder models to re-score the initial results. By default, the system uses `MS_MARCO_MINILM_L12_V2` (12 layers) for excellent quality.

```python
from semantic_search import create_orchestrator

# Option 1: Use default reranking (MS_MARCO_MINILM_L12_V2 - excellent quality)
orchestrator = create_orchestrator()  # Uses default MS-MARCO L12 model
orchestrator.load()

# Search with reranking (enabled by default)
result = orchestrator.query(
    "Who is Leslie Cheung?",
    top_k=5,
    enable_reranking=True,
    rerank_multiplier=5  # Fetch 25 candidates, rerank to top 5
)

# Option 2: Fully manual configuration with custom reranking model (advanced)
from semantic_search import (
    Orchestrator,
    create_vector_repository,
    create_embedding_provider,
    create_reranking_provider,
    CrossEncoderModels,
)

vector_repository = create_vector_repository("chromadb", db_path=".chroma")
collection = vector_repository.get_collection("leslie_knowledge")
indexed_model = collection.metadata.get("model")

embedding_provider = create_embedding_provider(
    "sentencetransformer",
    model_name=indexed_model
)

reranking_provider = create_reranking_provider(
    "sentencetransformer",
    model_name=CrossEncoderModels.MS_MARCO_MINILM_L2_V2,  # Fastest model
    batch_size=32
)

orchestrator = Orchestrator(
    vector_repository=vector_repository,
    embedding_provider=embedding_provider,
    reranking_provider=reranking_provider,
    collection_name="leslie_knowledge"
)
orchestrator.load()

# Search with custom reranking
result = orchestrator.query(
    "Who is Leslie Cheung?",
    top_k=5,
    enable_reranking=True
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

# Multilingual
CrossEncoderModels.MMARCO_MINILM_L12_V2    # Multilingual support
```

**Reranking Parameters:**

- `enable_reranking`: Enable/disable reranking (default: `True`)
- `rerank_multiplier`: How many initial candidates to fetch (default: `5`)
  - Initial fetch = `top_k * rerank_multiplier`
  - Example: `top_k=5, rerank_multiplier=5` → fetches 25 candidates, reranks to top 5
  - Higher values give more candidates but increase computation time

## Understanding Search Scores

The score ranges depend on whether reranking is enabled:

### Without Reranking (Vector Search Only)

- **Score Type:** Cosine similarity
- **Range:** [-1, 1] where 1 = identical, 0 = unrelated, -1= opposite meanings
- **Interpretation:**
  - 0.85-1.0: Excellent match
  - 0.70-0.84: Strong relevance
  - 0.50-0.69: Moderate relevance
  - Below 0.50: Weak relevance

### With Reranking (Default)

- **Score Type:** Cross-encoder logits (unbounded)
- **Typical Range:** -10 to +10 (but can be any value)
- **Interpretation:**
  - Higher = more relevant (e.g., +5, +8)
  - Lower = less relevant (e.g., -2, -5)
  - **Negative scores are normal** - they just indicate lower relative relevance
  - Use for **ranking within a query**, not comparing across queries

**Example:**

```python
# Without reranking: normalized scores
result = orchestrator.query("query", enable_reranking=False)
# Results: [(chunk1, 0.87), (chunk2, 0.82), ...]  ← Cosine similarities

# With reranking: unbounded scores
result = orchestrator.query("query", enable_reranking=True)
# Results: [(chunk2, 3.45), (chunk1, 1.23), (chunk3, -0.87), ...]  ← Cross-encoder logits
```

**Key Points:**

- Cross-encoder scores are **relative rankings**, not probabilities
- Negative scores don't mean "wrong" - just lower relevance within that query
- Always trust the ordering, not the absolute values
- For normalized scores [0, 1], disable reranking

See [docs/NOTES.md](docs/NOTES.md#understanding-search-scores-in-rag-systems) for comprehensive score documentation.

## REST API Usage

The REST API provides HTTP endpoints for programmatic access:

```python
import requests

# Start the server first: semantic-api --port 8000

# Health check
health = requests.get("http://localhost:8000/health").json()
print(f"Collection: {health['collection_name']}, Chunks: {health['num_chunks']}")

# Search
response = requests.post(
    "http://localhost:8000/search",
    json={
        "query": "What are Leslie Cheung's achievements?",
        "top_k": 5,
        "enable_reranking": True
    }
)

results = response.json()
for idx, result in enumerate(results['results'], 1):
    print(f"[{idx}] Score: {result['score']:.3f}")
    print(f"    {result['content'][:100]}...")
```

**cURL Example:**

```bash
# Health check
curl http://localhost:8000/health

# Search
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Leslie Cheung movies", "top_k": 5}'
```

**Interactive Documentation:**
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

See [REST_API.md](docs/REST_API.md) for complete API documentation, examples, and deployment guides.

## MCP Server (Claude Desktop Integration)

The MCP server exposes semantic search to LLMs for agentic RAG with lazy loading for fast startup:

```bash
# 1. Install with MCP support
uv pip install -e ".[mcp]"

# 2. Configure Claude Desktop
# Edit ~/Library/Application Support/Claude/claude_desktop_config.json
{
  "mcpServers": {
    "leslie-knowledge": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "semantic_search.interfaces.mcp_server"],
      "cwd": "/absolute/path/to/project",
      "description": "Semantic search over Leslie Cheung knowledge base"
    }
  }
}

# 3. Restart Claude Desktop
```

**Key Features:**

- **Lazy Loading**: Models load on first query (not startup) for instant connection
- **Fast Startup**: Server responds to Claude Desktop in <1 second
- **Smart Caching**: Models stay loaded between queries for fast responses

See [CLAUDE_DESKTOP_SETUP.md](docs/CLAUDE_DESKTOP_SETUP.md) for detailed setup.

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
  - `[api]` - fastapi, uvicorn, pydantic (for REST API server)
  - `[mcp]` - mcp (for Claude Desktop integration)
  - openai (for OpenAI embedding provider)

See `pyproject.toml` for full dependency list.

## License

MIT
