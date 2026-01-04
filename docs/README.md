# Documentation

Complete documentation for the Leslie Cheung RAG system.

## Quick Links

- [Installation Guide](INSTALLATION.md) - Setup with uv or pip
- [Claude Desktop Setup](CLAUDE_DESKTOP_SETUP.md) - MCP server integration
- [Main README](../README.md) - Quick start and overview

## System Overview

**Multi-Source RAG**: Combines Wikipedia articles and PDF books in one searchable collection.

**Structure-Based Chunking**: Uses markdown headings (`#` through `######`) as boundaries with 50-word overlap between chunks.

**Pluggable Embeddings**: Supports SentenceTransformers (local) and OpenAI (API).

## Architecture

```text
Source Documents (Wikipedia + PDF)
    ↓
Pre-processing (convert to markdown)
    ↓
Markdown Files (## headings format)
    ↓
Structure-Based Chunker (50-word overlap)
    ↓
Chunks with Metadata
    ↓
Embedding Provider (SentenceTransformer/OpenAI)
    ↓
ChromaDB Collection (HNSW index)
    ↓
Semantic Search
```

## Workflow

### 1. Process Sources

**Wikipedia:**
```bash
python scripts/wiki_text_process.py
# Output: data/Leslie_Cheung_wiki_cleaned.md
```

**PDF:**
```bash
python scripts/pdf_text_process.py
# Output: data/leslie_cheung_bio_cleaned.md
```

### 2. Index

```bash
# Use defaults from constants
semantic-index

# Custom files
semantic-index --files '{"files":[{"path":"...","source_type":"..."}]}'

# Custom parameters
semantic-index --words 400 --overlap-words 50 --max-words 600
```

### 3. Search

```bash
semantic-search
semantic-search --top-k 10
```

## Configuration

All defaults in `src/semantic_search/constants.py`:

```python
DEFAULT_COLLECTION_NAME = "leslie_knowledge"
DEFAULT_CHROMA_DB_PATH = ".chroma"
DEFAULT_TARGET_WORDS = 400
DEFAULT_MAX_WORDS = 600
DEFAULT_MIN_WORDS = 50
DEFAULT_OVERLAP_WORDS = 50

DEFAULT_INDEX_FILES = {
    "files": [
        {"path": "data/Leslie_Cheung_wiki_cleaned.md", "source_type": "wikipedia", ...},
        {"path": "data/leslie_cheung_bio_cleaned.md", "source_type": "pdf", ...}
    ]
}
```

**Note**: Batch sizes are configured per embedding provider (not in constants):
- `SentenceTransformerProvider(batch_size=32)` - Default for local models
- `OpenAIEmbeddingProvider(batch_size=100)` - Default for API models

## Python API

### Indexing

```python
from semantic_search import DocumentIndexer, SentenceTransformerProvider
from semantic_search.constants import DEFAULT_INDEX_FILES

# Create provider with optional batch_size for memory control
provider = SentenceTransformerProvider(batch_size=32)  # Default is 32

indexer = DocumentIndexer(
    embedding_provider=provider,
    target_words=400,
    overlap_words=50
)

indexer.index_document(
    files=DEFAULT_INDEX_FILES["files"],
    collection_name="leslie_knowledge",
    chroma_db_path=".chroma"
)
```

### Searching

```python
from semantic_search import QueryOrchestrator

orchestrator = QueryOrchestrator(
    collection_name="leslie_knowledge",
    chroma_db_path=".chroma"
)
orchestrator.load()

result = orchestrator.query("Who is Leslie Cheung?", top_k=5)
print(orchestrator.format_results(result["query"], result["results"]))
```

## API Reference

### Core Classes

**DocumentChunker**
- Chunks markdown by headings with overlap
- Parameters: `target_words`, `max_words`, `min_words`, `overlap_words`

**DocumentIndexer**
- Indexes multiple files to ChromaDB
- Methods: `index_document(files, collection_name, chroma_db_path, append)`

**QueryOrchestrator**
- Coordinates search strategies
- Methods: `load()`, `query(text, top_k)`, `format_results(query, results)`

**SemanticSearcher**
- Searches via ChromaDB
- Methods: `load()`, `search(query, top_k)`

### Embedding Providers

**SentenceTransformerProvider**
```python
from semantic_search import SentenceTransformerProvider, SentenceTransformerModels

# Default (384 dims, fast)
provider = SentenceTransformerProvider(batch_size=32)  # Default is 32

# Best quality (1024 dims)
provider = SentenceTransformerProvider(
    model_name=SentenceTransformerModels.BGE_LARGE_EN_V1_5,
    batch_size=16  # Smaller batch for larger models
)
```

**OpenAIEmbeddingProvider**
```python
from semantic_search import OpenAIEmbeddingProvider

provider = OpenAIEmbeddingProvider(
    model_name="text-embedding-3-small",
    api_key="sk-...",
    batch_size=100  # Default is 100, can handle larger batches
)
```

## File List Format

JSON structure for specifying files to index:

```json
{
  "files": [
    {
      "path": "data/file.md",
      "source_type": "wikipedia|pdf|web|...",
      "source_url": "https://... (optional)"
    }
  ]
}
```

Each chunk gets metadata:
- `source_type` - Type of source
- `source_url` - Original URL
- `source_file` - Filename
- `chapter` - Section name from markdown heading
- `word_count` - Chunk word count
- `has_overlap` - Whether chunk has overlap from previous

## Chunking Strategy

**Why structure-based?**
- Documents already have meaningful structure (headings)
- No ML model needed (fast)
- Preserves semantic boundaries
- Well-tuned for biographical content

**Why overlap?**
- Prevents information loss at boundaries
- Context for sentences near chunk edges
- 50 words = ~2-3 sentences

**Parameters:**
- Target: 400 words (matches embedding capacity)
- Max: 600 words (prevents runaway chunks)
- Min: 50 words (filters noise)
- Overlap: 50 words (low redundancy, good context)

## MCP Server

See [CLAUDE_DESKTOP_SETUP.md](CLAUDE_DESKTOP_SETUP.md) for complete setup.

**Quick version:**
1. Install: `uv pip install -e ".[mcp]"`
2. Configure `claude_desktop_config.json` with absolute paths
3. Restart Claude Desktop

## Tuning Parameters

**Want smaller, more precise chunks?**
- Decrease `--words` to 200-300

**Want more context per chunk?**
- Increase `--words` to 600-800
- Increase `--max-words` to 800-1000

**Want more overlap?**
- Increase `--overlap-words` to 75-100

**Different embedding model?**
- Pass `embedding_provider` to DocumentIndexer and QueryOrchestrator
- Must use same model for indexing and searching

## Testing

```bash
# Index with defaults
semantic-index

# Verify chunks created
python -c "
import chromadb
client = chromadb.PersistentClient(path='.chroma')
collection = client.get_collection('leslie_knowledge')
print(f'Chunks: {collection.count()}')
"

# Test search
echo "Who is Leslie Cheung?" | semantic-search
```

## Resources

- [Sentence Transformers](https://www.sbert.net/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [Model Context Protocol](https://modelcontextprotocol.io/)
