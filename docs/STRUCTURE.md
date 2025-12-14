# Project Structure

This document explains the reorganized project structure.

## Directory Layout

```
all-minilm-l6-v2/
├── src/semantic_search/       # Core library (importable package)
│   ├── __init__.py            # Package exports
│   ├── chunker.py             # Document chunking logic
│   ├── indexer.py             # Document indexing
│   ├── searcher.py            # Semantic search
│   └── mcp_server.py          # MCP server for agentic RAG
│
├── scripts/                   # Executable scripts
│   ├── index.py               # Index documents CLI
│   ├── search_cli.py          # Search interface CLI
│   ├── benchmark.py           # Performance benchmarking
│   └── demo.py                # Simple demo (old main.py)
│
├── docs/                      # All documentation
│   ├── README.md              # Main documentation
│   ├── STRUCTURE.md           # This file
│   ├── plan.md                # Project roadmap
│   ├── notes.md               # Technical notes
│   ├── rag.md                 # RAG implementation guide
│   └── MCP_SETUP.md           # MCP server setup
│
├── data/                      # Input documents
│   ├── alice.txt              # Example: Alice in Wonderland
│   └── .gitignore             # Ignore large data files
│
├── .cache/                    # Generated indexes
│   ├── alice_index.pkl        # Cached document index
│   └── .gitignore             # Ignore all cache files
│
├── tests/                     # Unit tests (future)
│   └── (to be implemented)
│
├── .venv/                     # Virtual environment
├── .gitignore                 # Root gitignore
├── .gitlint                   # Commit message rules
├── .pre-commit-config.yaml    # Pre-commit hooks
├── mcp_config.json            # MCP server configuration
└── README.md                  # Quick start guide
```

## Key Principles

### 1. Separation of Concerns
- **src/**: Reusable library code (pure logic, no CLI)
- **scripts/**: Command-line interfaces that use the library
- **docs/**: All documentation in one place
- **data/**: Input files
- **.cache/**: Generated files (gitignored)

### 2. Importable as Package

The `src/semantic_search/` directory is a proper Python package:

```python
# Can now do this:
from semantic_search import DocumentChunker, DocumentIndexer, SemanticSearcher

# Create chunker
chunker = DocumentChunker(target_words=400)

# Create indexer
indexer = DocumentIndexer()
indexer.index_document("document.txt", "output.pkl")

# Create searcher
searcher = SemanticSearcher("output.pkl")
searcher.load()
results = searcher.search("my query")
```

### 3. Scripts Use the Library

Scripts are thin wrappers around the library:

```python
# scripts/index.py
from semantic_search import DocumentIndexer

indexer = DocumentIndexer()
indexer.index_document(args.input, args.output)
```

### 4. Clean Separation of Generated Files

- **Source code**: Tracked in git
- **Data files**: In `data/`, optionally tracked (large files ignored)
- **Generated indexes**: In `.cache/`, never tracked (can be regenerated)

## Usage Examples

### Indexing

```bash
# Index with defaults (data/alice.txt → .cache/alice_index.pkl)
python scripts/index.py

# Index custom file
python scripts/index.py path/to/document.txt -o path/to/output.pkl

# Customize chunking
python scripts/index.py data/alice.txt -w 500 -b 64
```

### Searching

```bash
# Interactive search
python scripts/search_cli.py

# Single query
python scripts/search_cli.py "white rabbit"

# Custom index
python scripts/search_cli.py -i path/to/index.pkl "my query"

# More results
python scripts/search_cli.py -k 10 "cheshire cat"
```

### As a Library

```python
# In your own Python code
import sys
sys.path.insert(0, 'path/to/all-minilm-l6-v2/src')

from semantic_search import DocumentIndexer, SemanticSearcher

# Index
indexer = DocumentIndexer(target_words=400)
stats = indexer.index_document("my_doc.txt", "my_index.pkl")

# Search
searcher = SemanticSearcher("my_index.pkl")
searcher.load()
results = searcher.search("my query", top_k=5)

for chunk, score in results:
    print(f"[{score:.3f}] {chunk['metadata']['chapter']}")
    print(chunk['content'][:200])
```

## Migration from Old Structure

### Old → New

| Old Location | New Location | Notes |
|---|---|---|
| `chunker.py` | `src/semantic_search/chunker.py` | Unchanged |
| `index_documents.py` | `src/semantic_search/indexer.py` | Refactored into class |
| `search.py` | `src/semantic_search/searcher.py` | Refactored into class |
| `main.py` | `scripts/demo.py` | Simple demo |
| `benchmark.py` | `scripts/benchmark.py` | Unchanged |
| `mcp_server.py` | `src/semantic_search/mcp_server.py` | Updated paths |
| `*.md` | `docs/*.md` | Documentation |
| `alice.txt` | `data/alice.txt` | Data |
| `alice_index.pkl` | `.cache/alice_index.pkl` | Cache |

### Breaking Changes

1. **Import paths changed**:
   ```python
   # Old
   from chunker import DocumentChunker

   # New
   from semantic_search import DocumentChunker
   ```

2. **Script locations changed**:
   ```bash
   # Old
   python index_documents.py

   # New
   python scripts/index.py
   ```

3. **MCP server path changed**:
   ```json
   # Old
   "args": ["/path/to/mcp_server.py"]

   # New
   "args": ["-m", "semantic_search.mcp_server"],
   "cwd": "/path/to/src"
   ```

## Benefits of New Structure

### For Development
- Clear where to find things
- Easy to add tests
- Can import as library
- Follows Python best practices

### For Users
- Simple command-line interface
- Clear documentation location
- Can use as library in their own code

### For Maintenance
- Easy to extend
- Clear boundaries between components
- Generated files separated from source
- Ready for distribution (PyPI, etc.)
