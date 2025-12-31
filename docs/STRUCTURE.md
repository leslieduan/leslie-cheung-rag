# Project Structure

Complete overview of the Wikipedia semantic search codebase organization.

## Directory Layout

```
all-minilm-l6-v2/
├── src/semantic_search/          # Core library (importable package)
│   ├── __init__.py               # Package exports
│   ├── chunker.py                # Semantic chunking logic
│   ├── indexer.py                # Document indexing
│   ├── searcher.py               # Semantic search
│   ├── mcp_server.py             # MCP server for Claude Desktop
│   └── cli.py                    # CLI command implementations
│
├── scripts/                      # Utility scripts
│   ├── wiki_text_process.py      # Wikipedia fetcher & cleaner
│   ├── index.py                  # Legacy indexing script
│   └── search_cli.py             # Legacy search script
│
├── docs/                         # Documentation
│   ├── README.md                 # Complete documentation
│   ├── STRUCTURE.md              # This file
│   ├── INSTALLATION.md           # Installation guide
│   ├── MCP_SETUP.md              # MCP server setup
│   ├── plan.md                   # Project roadmap
│   ├── notes.md                  # Technical notes
│   └── rag.md                    # RAG concepts
│
├── data/                         # Wikipedia cleaned text
│   ├── Leslie_Cheung_cleaned.txt # Example Wikipedia article
│   └── .gitignore                # Ignore large files
│
├── .cache/                       # Generated indexes
│   ├── leslie_cheung_index.pkl   # Cached document index
│   └── .gitignore                # Ignore all cache files
│
├── tests/                        # Unit tests (future)
│   └── (to be implemented)
│
├── .venv/                        # Virtual environment
├── .gitignore                    # Root gitignore
├── .python-version               # Python version (3.9)
├── pyproject.toml                # Project metadata & dependencies
├── requirements.txt              # Simple dependency list
├── mcp_config.json               # Example MCP configuration
└── README.md                     # Quick start guide
```

## Core Library (`src/semantic_search/`)

### `__init__.py` - Package Exports

Defines what gets exported when importing the package:

```python
from .chunker import Chunk, DocumentChunker
from .indexer import DocumentIndexer
from .searcher import SemanticSearcher

__version__ = "0.1.0"
__all__ = ["Chunk", "DocumentChunker", "DocumentIndexer", "SemanticSearcher"]
```

**Usage:**
```python
from semantic_search import DocumentChunker, DocumentIndexer, SemanticSearcher
```

### `chunker.py` - Semantic Chunking

**Purpose:** Splits Wikipedia documents into topic-aligned chunks using sentence similarity.

**Key Classes:**
- `Chunk` - Dataclass representing a text chunk with metadata
- `DocumentChunker` - Semantic chunking engine

**How it works:**
1. Splits text into Wikipedia sections (using `===` markers)
2. Embeds each sentence with the transformer model
3. Calculates similarity between adjacent sentences
4. Creates chunk boundaries when similarity drops below threshold
5. Respects min/max word constraints

**Key Methods:**
```python
chunker = DocumentChunker(
    target_words=400,
    max_words=600,
    min_words=50,
    similarity_threshold=0.5
)
chunks = chunker.chunk_text(text, source_file="article.txt")
```

### `indexer.py` - Document Indexing

**Purpose:** Orchestrates the indexing process - chunking, embedding, and persisting.

**Key Class:** `DocumentIndexer`

**Process:**
1. Reads document from file
2. Chunks using `DocumentChunker`
3. Generates embeddings for each chunk
4. Packages chunks + embeddings + metadata
5. Saves to pickle file

**Key Methods:**
```python
indexer = DocumentIndexer(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    target_words=400,
    similarity_threshold=0.5,
    batch_size=32
)
stats = indexer.index_document(
    filepath="data/Leslie_Cheung_cleaned.txt",
    output_file=".cache/leslie_cheung_index.pkl"
)
```

### `searcher.py` - Semantic Search

**Purpose:** Searches indexed documents using semantic similarity.

**Key Class:** `SemanticSearcher`

**Process:**
1. Loads index file (chunks + embeddings)
2. Loads transformer model
3. Embeds query
4. Computes cosine similarity (dot product)
5. Returns top-k results

**Key Methods:**
```python
searcher = SemanticSearcher(".cache/leslie_cheung_index.pkl")
searcher.load()
results = searcher.search("Who is Leslie Cheung?", top_k=5)
formatted = searcher.format_results("Who is Leslie Cheung?", results)
```

### `mcp_server.py` - MCP Server

**Purpose:** Exposes semantic search as an MCP tool for Claude Desktop.

**Key Components:**
- Tool definition for `semantic_search`
- Server initialization with index loading
- Tool handler that calls `SemanticSearcher`

**Architecture:**
```python
# Global state
searcher = None

# Server setup
app = Server("semantic-search")

@app.list_tools()
async def list_tools() -> list[Tool]:
    return [Tool(...)]

@app.call_tool()
async def call_tool(name: str, arguments: dict):
    results = searcher.search(query, top_k)
    return [TextContent(type="text", text=response)]
```

**Usage:**
```bash
python -m semantic_search.mcp_server
```

### `cli.py` - CLI Commands

**Purpose:** Command-line interface implementations.

**Functions:**
- `index_main()` - Entry point for `semantic-index` command
- `search_main()` - Entry point for `semantic-search` command

**Registered in `pyproject.toml`:**
```toml
[project.scripts]
semantic-index = "semantic_search.cli:index_main"
semantic-search = "semantic_search.cli:search_main"
```

## Scripts (`scripts/`)

### `wiki_text_process.py` - Wikipedia Processor

**Purpose:** Fetches and cleans Wikipedia articles.

**What it does:**
1. Fetches wikitext from Wikipedia API
2. Parses with `mwparserfromhell`
3. Removes infoboxes, citations, references, navboxes
4. Removes `<ref>` tags
5. Extracts clean sections
6. Saves to `data/` folder

**Usage:**
```bash
python scripts/wiki_text_process.py
```

**Output:**
```
data/Leslie_Cheung_cleaned.txt
```

### `index.py` - Legacy Indexing Script

**Purpose:** Alternative entry point for indexing (being phased out in favor of CLI command).

**Usage:**
```bash
python scripts/index.py data/article.txt
```

### `search_cli.py` - Legacy Search Script

**Purpose:** Alternative entry point for search (being phased out in favor of CLI command).

**Usage:**
```bash
python scripts/search_cli.py
```

## Documentation (`docs/`)

### `README.md`
Complete documentation including:
- Features
- Installation
- Quick start
- How it works
- Usage guide
- API reference
- Examples

### `INSTALLATION.md`
Detailed installation instructions with uv and pip options.

### `MCP_SETUP.md`
Step-by-step guide for setting up MCP server with Claude Desktop.

### `STRUCTURE.md`
This file - explains codebase organization.

### Other Docs
- `plan.md` - Project roadmap and future features
- `notes.md` - Technical notes on embeddings
- `rag.md` - RAG concepts and implementation

## Key Principles

### 1. Separation of Concerns

- **`src/semantic_search/`** - Pure library code (no CLI, no file paths)
- **`scripts/`** - Utility scripts for specific tasks
- **`docs/`** - All documentation centralized
- **`data/`** - Input documents (Wikipedia cleaned text)
- **`.cache/`** - Generated files (gitignored, can be regenerated)

### 2. Importable as Package

The project is a proper Python package:

```python
# Install
uv pip install -e ".[mcp]"

# Use anywhere
from semantic_search import DocumentIndexer, SemanticSearcher

indexer = DocumentIndexer()
indexer.index_document("article.txt", "index.pkl")

searcher = SemanticSearcher("index.pkl")
searcher.load()
results = searcher.search("query")
```

### 3. CLI Commands via Entry Points

Instead of calling scripts directly, use installed commands:

```bash
# Old way (still works)
python scripts/index.py data/article.txt

# New way (preferred)
semantic-index data/article.txt
```

### 4. Clean Dependency Management

**pyproject.toml** - Modern standard:
```toml
[project]
dependencies = ["sentence-transformers>=2.0.0", "numpy>=1.20.0"]

[project.optional-dependencies]
mcp = ["mcp>=0.1.0"]
dev = ["pytest>=7.0.0", "black>=23.0.0", ...]
```

**requirements.txt** - Simple alternative:
```txt
sentence-transformers>=2.0.0
numpy>=1.20.0
```

### 5. Semantic Chunking First

Unlike traditional RAG systems with fixed-size chunks, this project uses **semantic chunking**:

- Analyzes sentence similarity
- Detects topic boundaries
- Creates natural chunks
- Better retrieval quality

## Data Flow

### Indexing Pipeline

```
Wikipedia Article (raw HTML)
      ↓
[wiki_text_process.py] ── Fetch & clean via MediaWiki API
      ↓
Cleaned Text (data/Leslie_Cheung_cleaned.txt)
      ↓
[semantic-index] ── Uses DocumentIndexer
      ↓
DocumentChunker.chunk_text()
  ├─ Split into sections
  ├─ Embed sentences
  ├─ Calculate similarity
  └─ Create chunks at boundaries
      ↓
Chunks (topic-aligned)
      ↓
model.encode(chunks)
      ↓
Embeddings (384-dim vectors)
      ↓
Package & Save (.cache/leslie_cheung_index.pkl)
```

### Search Pipeline

```
User Query ("Who is Leslie Cheung?")
      ↓
[semantic-search] ── Uses SemanticSearcher
      ↓
SemanticSearcher.load()
  ├─ Load index from .pkl
  └─ Load transformer model
      ↓
model.encode(query)
      ↓
Query Embedding (384-dim vector)
      ↓
Cosine Similarity (dot product)
      ↓
chunk_embeddings @ query_embedding
      ↓
Scores [0.668, 0.637, 0.609, ...]
      ↓
Sort & Return top-k
      ↓
Formatted Results
```

### MCP Server Pipeline

```
Claude Desktop
      ↓
User: "Tell me about Leslie Cheung"
      ↓
Claude decides to search
      ↓
MCP Protocol (stdio)
      ↓
semantic_search.mcp_server
      ↓
searcher.search(query, top_k)
      ↓
Results returned to Claude
      ↓
Claude synthesizes answer
```

## File Formats

### Index File (`.pkl`)

Pickled dictionary containing:

```python
{
    "chunks": [
        {
            "chunk_id": "Leslie_Cheung_cleaned.txt_chunk_0000",
            "content": "Leslie Cheung was...",
            "metadata": {
                "source_file": "Leslie_Cheung_cleaned.txt",
                "chunk_index": 0,
                "chapter": "Introduction",
                "word_count": 234,
                "char_count": 1456
            },
            "embedding": np.array([0.123, -0.456, ...])  # 384-dim
        },
        ...
    ],
    "index_metadata": {
        "source_files": ["Leslie_Cheung_cleaned.txt"],
        "num_chunks": 33,
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "created_at": "2024-01-15T10:30:00",
        "total_words": 4618,
        "embedding_dim": 384
    }
}
```

### Wikipedia Cleaned Text Format

```
================================================================================
Section Title
================================================================================

Section content text goes here...

================================================================================
Next Section
================================================================================

More content...
```

## Adding New Features

### Adding a New Wikipedia Article

1. **Edit fetcher:**
   ```python
   # scripts/wiki_text_process.py
   title = "Albert_Einstein"  # Change this
   ```

2. **Fetch:**
   ```bash
   python scripts/wiki_text_process.py
   ```

3. **Index:**
   ```bash
   semantic-index data/Albert_Einstein_cleaned.txt \
     --output .cache/einstein_index.pkl
   ```

4. **Search:**
   ```bash
   semantic-search --index .cache/einstein_index.pkl
   ```

### Adding a New CLI Command

1. **Add function to `cli.py`:**
   ```python
   def my_command_main():
       # Implementation
       pass
   ```

2. **Register in `pyproject.toml`:**
   ```toml
   [project.scripts]
   my-command = "semantic_search.cli:my_command_main"
   ```

3. **Reinstall:**
   ```bash
   uv pip install -e ".[mcp]"
   ```

4. **Use:**
   ```bash
   my-command
   ```

### Adding a New MCP Tool

Edit `src/semantic_search/mcp_server.py`:

```python
@app.list_tools()
async def list_tools():
    return [
        Tool(name="semantic_search", ...),
        Tool(name="list_sections", ...)  # New tool
    ]

@app.call_tool()
async def call_tool(name: str, arguments: dict):
    if name == "semantic_search":
        # ...
    elif name == "list_sections":
        # New implementation
        pass
```

## Testing Structure

### Unit Tests (Future)

```
tests/
├── __init__.py
├── test_chunker.py      # Test semantic chunking
├── test_indexer.py      # Test document indexing
├── test_searcher.py     # Test semantic search
└── test_integration.py  # End-to-end tests
```

### Manual Testing

```bash
# Test indexing
semantic-index --words 400 --threshold 0.5

# Test search
echo "test query" | semantic-search

# Test MCP server
python -m semantic_search.mcp_server
```

## Development Workflow

1. **Make changes** to `src/semantic_search/`
2. **No reinstall needed** (editable install with `-e`)
3. **Test changes:**
   ```bash
   # Test in Python
   python -c "from semantic_search import DocumentChunker; ..."

   # Test CLI
   semantic-index

   # Test MCP
   python -m semantic_search.mcp_server
   ```
4. **Update docs** if API changed
5. **Commit changes** (pre-commit hooks run automatically if configured)

## Performance Considerations

### Model Loading
- Model loaded once and cached
- First search: ~2 seconds (load model)
- Subsequent searches: ~100ms

### Index Size
- Small (< 100 chunks): ~50ms search
- Medium (100-1000 chunks): ~200ms search
- Large (> 1000 chunks): Consider FAISS

### Chunking Strategy
- Semantic chunking: Slower (needs embedding) but better quality
- Benefits: Topic-aligned chunks, better retrieval
- Trade-off: Extra model inference during chunking

## Future Structure Improvements

- Add `tests/` with pytest
- Add `examples/` directory
- Split docs into tutorials vs reference
- Add `.github/workflows/` for CI/CD
- Consider moving to `src` layout for pyproject.toml
