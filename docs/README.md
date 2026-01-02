# Wikipedia Semantic Search - Documentation

Complete guide for the Wikipedia semantic search engine with structure-based chunking.

## Table of Contents

- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [How It Works](#how-it-works)
- [Usage Guide](#usage-guide)
- [API Reference](#api-reference)
- [MCP Server](#mcp-server)
- [Development](#development)

## Features

### 🧠 Structure-Based Chunking

Unlike traditional fixed-size chunking, our system uses Wikipedia's natural structure:

- **Section-Based**: Uses Wikipedia section markers (===) as primary boundaries
- **Paragraph-Aware**: Splits large sections by paragraphs when needed
- **No ML Required**: Fast chunking without embedding sentences
- **Size Constraints**: Enforces min (50 words) and max (600 words) limits

**Result**: Chunks align with Wikipedia's natural organization, improving retrieval quality.

### 🔍 Semantic Search

- **Natural Language Queries**: Search using conversational questions
- **Pluggable Embedding Models**: Swap between SentenceTransformers, OpenAI, or custom providers
- **Multiple Dimensions**: Support from 384-dim (fast) to 3072-dim (best quality)
- **Cosine Similarity**: Finds semantically similar content, not just keyword matches
- **Ranked Results**: Returns top-k results sorted by relevance score
- **Fast**: Uses ChromaDB with HNSW indexing for efficient similarity search

### 📊 Wikipedia Processing

- **Automated Fetching**: Downloads Wikipedia articles via MediaWiki API
- **Smart Cleaning**: Removes infoboxes, citations, references, navboxes
- **Section Preservation**: Maintains Wikipedia section structure
- **Format Standardization**: Converts to clean text format for indexing

### 🚀 Fast & Efficient

- **uv Package Manager**: 10-100x faster than pip
- **Batch Processing**: Embeds multiple chunks at once
- **Cached Embeddings**: Stores embeddings to avoid recomputation
- **Efficient Search**: Uses numpy optimized operations

## Installation

See [INSTALLATION.md](INSTALLATION.md) for detailed installation instructions.

**Quick install:**

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create venv and install
uv venv
source .venv/bin/activate
uv pip install -e ".[mcp]"
```

## Quick Start

### 1. Fetch Wikipedia Article

```bash
python scripts/wiki_text_process.py
```

This fetches the "Leslie_Cheung" Wikipedia page and creates `data/Leslie_Cheung_cleaned.txt`.

**To index a different article**, edit the script:

```python
# In scripts/wiki_text_process.py, line 144
title = "Your_Article_Title"  # e.g., "Albert_Einstein"
```

### 2. Index with Structure-Based Chunking

```bash
semantic-index
```

Creates ChromaDB collection in `.chroma/` with:

- Structure-based chunks (one per Wikipedia section)
- 384-dim embeddings (with HNSW indexing)
- Metadata (section names, word counts)

### 3. Search

```bash
semantic-search
```

Enter queries like:

- "Who is Leslie Cheung?"
- "What films did he act in?"
- "Tell me about his death"

## How It Works

### Architecture Overview

```text
Wikipedia Article
      ↓
[Wikipedia Fetcher] ── Cleans formatting, removes cruft
      ↓
Cleaned Text (sections with === markers)
      ↓
[Structure-Based Chunker] ── Uses sections & paragraphs as boundaries
      ↓
Chunks (section-aligned)
      ↓
[Embedding Provider] ── SentenceTransformer, OpenAI, or custom
      ↓
Embeddings (384-3072 dims, normalized)
      ↓
[Indexer] ── Saves chunks + embeddings to ChromaDB
      ↓
ChromaDB Collection (HNSW index)
      ↓
[Query Orchestrator] ── Coordinates search strategies
      ↓
[Semantic Searcher] ── Embeds query via provider, searches ChromaDB
      ↓
Ranked Results
```

### Structure-Based Chunking Process

**Step 1: Parse Wikipedia sections**

```text
================================================================================
Introduction
================================================================================

Leslie Cheung was a Hong Kong singer...

================================================================================
Early life
================================================================================

Cheung was born in Kowloon...
```

**Step 2: Process each section**

For each Wikipedia section:

1. **Check section size**

   ```python
   if section_words <= max_words:
       create_single_chunk(section)  # Keep small sections intact
   ```

2. **Split large sections by paragraphs**

   ```python
   paragraphs = section.split("\n\n")
   current_chunk = []
   for paragraph in paragraphs:
       if current_words + paragraph_words > max_words:
           save_chunk(current_chunk)
           current_chunk = [paragraph]
       else:
           current_chunk.append(paragraph)
   ```

3. **Create chunks with metadata**
   ```python
   chunk = Chunk(
       content=text,
       metadata={
           "source_file": "Leslie_Cheung_cleaned.txt",
           "chunk_index": 0,
           "chapter": "Introduction",
           "word_count": 323
       }
   )
   ```

**Example**:

```text
Section: "Early life" (1,200 words)
  Too large for single chunk (max 600 words)

  Split by paragraphs:
    Paragraph 1: "Cheung was born..." (180 words)
    Paragraph 2: "He attended school..." (220 words)
    Paragraph 3: "In his youth..." (240 words)
    Paragraph 4: "His family..." (560 words - too long!)

  Result: Three chunks
    Chunk 1: Paragraphs 1-2 (400 words)
    Chunk 2: Paragraph 3 (240 words)
    Chunk 3: Paragraph 4 (560 words)
```

### Search Process

**Step 1: Embed query**

```python
query = "Who is Leslie Cheung?"
query_embedding = model.encode(query, normalize_embeddings=True)
# [0.345, -0.234, 0.567, ...]
```

**Step 2: Calculate similarity to all chunks**

```python
chunk_embeddings = [chunk1_emb, chunk2_emb, chunk3_emb, ...]
scores = chunk_embeddings @ query_embedding  # Dot product
# [0.668, 0.637, 0.609, ...]
```

**Step 3: Return top-k**

```python
top_indices = np.argsort(scores)[::-1][:k]
results = [(chunks[i], scores[i]) for i in top_indices]
```

## Usage Guide

### CLI Commands

#### `semantic-index` - Index Documents

```bash
# Basic usage
semantic-index

# Index specific file
semantic-index data/Albert_Einstein_cleaned.txt

# Custom parameters
semantic-index \
  --words 400 \
  --max-words 600 \
  --min-words 50 \
  --batch-size 32 \
  --collection wikipedia \
  --chroma-db .chroma
```

**Parameters:**

- `--words, -w`: Target words per chunk (default: 400)
- `--max-words`: Maximum words before forcing a split (default: 600)
- `--min-words`: Minimum words for a valid chunk (default: 50)
- `--batch-size, -b`: Embedding batch size (default: 32)
- `--collection, -c`: ChromaDB collection name (default: wikipedia)
- `--chroma-db`: ChromaDB directory path (default: .chroma)

#### `semantic-search` - Search Indexed Documents

```bash
# Interactive mode
semantic-search

# Search specific collection
semantic-search --collection my_docs --chroma-db .db

# Return more results
semantic-search --top-k 10
```

**Parameters:**

- `--collection, -c`: ChromaDB collection name (default: wikipedia)
- `--chroma-db`: ChromaDB directory path (default: .chroma)
- `--top-k, -k`: Number of results to return (default: 5)

### Python API

#### Indexing

**Basic Usage (Default Model)**:

```python
from semantic_search import DocumentIndexer, SentenceTransformerProvider

# Create default provider (all-MiniLM-L6-v2, 384 dims)
provider = SentenceTransformerProvider()

# Create indexer
indexer = DocumentIndexer(
    embedding_provider=provider,
    target_words=400,
    max_words=600,
    min_words=50,
    batch_size=32
)

# Index document
stats = indexer.index_document(
    filepath="data/Leslie_Cheung_cleaned.txt",
    collection_name="wikipedia",
    chroma_db_path=".chroma",
    verbose=True
)

print(f"Created {stats['num_chunks']} chunks")
print(f"Found {stats['num_sections']} Wikipedia sections")
```

**Using Different Models**:

```python
from semantic_search import (
    DocumentIndexer,
    SentenceTransformerProvider,
    SentenceTransformerModels,
    OpenAIEmbeddingProvider,
)

# Option 1: BGE-large for best quality (1024 dims)
provider = SentenceTransformerProvider(
    model_name=SentenceTransformerModels.BGE_LARGE_EN_V1_5
)

# Option 2: OpenAI embeddings (1536 or 3072 dims)
# provider = OpenAIEmbeddingProvider(
#     model_name="text-embedding-3-small",
#     api_key="sk-..."
# )

# Create indexer with chosen provider
indexer = DocumentIndexer(
    embedding_provider=provider,
    target_words=400,
    max_words=600,
    min_words=50,
    batch_size=16  # Smaller batch for larger models
)

stats = indexer.index_document(
    filepath="data/Leslie_Cheung_cleaned.txt",
    collection_name="wikipedia",
    chroma_db_path=".chroma"
)
```

#### Searching

**Basic Usage (Default Model)**:

```python
from semantic_search import QueryOrchestrator

# Create orchestrator (uses default all-MiniLM-L6-v2 model)
orchestrator = QueryOrchestrator(
    collection_name="wikipedia",
    chroma_db_path=".chroma"
)
orchestrator.load(verbose=True)

# Search
result = orchestrator.query("Who is Leslie Cheung?", top_k=5)

# Display results
print(orchestrator.format_results(result["query"], result["results"]))

# Or process manually
for chunk_data, score in result["results"]:
    print(f"Score: {score:.3f}")
    print(f"Section: {chunk_data['metadata']['chapter']}")
    print(f"Content: {chunk_data['content'][:200]}...")
    print()
```

**Using Same Provider as Indexing**:

```python
from semantic_search import (
    QueryOrchestrator,
    SentenceTransformerProvider,
    SentenceTransformerModels,
)

# IMPORTANT: Use same provider as indexing!
provider = SentenceTransformerProvider(
    model_name=SentenceTransformerModels.BGE_LARGE_EN_V1_5
)

# Create orchestrator with same provider
orchestrator = QueryOrchestrator(
    collection_name="wikipedia",
    chroma_db_path=".chroma",
    embedding_provider=provider
)
orchestrator.load()

# Search
result = orchestrator.query("Who is Leslie Cheung?", top_k=5)
print(orchestrator.format_results(result["query"], result["results"]))
```

#### Custom Chunking

```python
from semantic_search import DocumentChunker

# Create chunker
chunker = DocumentChunker(
    target_words=400,
    max_words=600,
    min_words=50
)

# Chunk text
with open("data/article.txt") as f:
    text = f.read()

chunks = chunker.chunk_text(text, source_file="article.txt")

for chunk in chunks:
    print(f"Section: {chunk.metadata['chapter']}")
    print(f"Words: {chunk.metadata['word_count']}")
    print(f"Content: {chunk.content[:100]}...")
    print()
```

## API Reference

### EmbeddingProvider (Abstract Base Class)

**Purpose**: Abstract interface for embedding model implementations.

**Methods:**

- `embed(texts: List[str], normalize: bool = True) -> np.ndarray`
- `get_dimension() -> int`
- `get_model_name() -> str`

### SentenceTransformerProvider

**Purpose**: Embedding provider using local SentenceTransformer models.

**Constructor:**

```python
SentenceTransformerProvider(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
)
```

**Example:**

```python
from semantic_search import SentenceTransformerProvider, SentenceTransformerModels

# Use default model (384 dims)
provider = SentenceTransformerProvider()

# Use BGE-large (1024 dims)
provider = SentenceTransformerProvider(
    model_name=SentenceTransformerModels.BGE_LARGE_EN_V1_5
)
```

### OpenAIEmbeddingProvider

**Purpose**: Embedding provider using OpenAI API.

**Constructor:**

```python
OpenAIEmbeddingProvider(
    model_name: str = "text-embedding-3-small",
    api_key: str = None,
    batch_size: int = 100
)
```

**Example:**

```python
from semantic_search import OpenAIEmbeddingProvider

provider = OpenAIEmbeddingProvider(
    model_name="text-embedding-3-small",  # 1536 dims
    api_key="sk-..."
)
```

### SentenceTransformerModels

**Purpose**: Constants for commonly used SentenceTransformer models.

**Models:**

```python
# Fast models (384 dims)
SentenceTransformerModels.ALL_MINILM_L6_V2      # Fastest, default
SentenceTransformerModels.BGE_SMALL_EN_V1_5     # SOTA quality

# Balanced models (768 dims)
SentenceTransformerModels.ALL_MPNET_BASE_V2     # Good quality
SentenceTransformerModels.BGE_BASE_EN_V1_5      # Better quality

# Best quality (1024 dims)
SentenceTransformerModels.BGE_LARGE_EN_V1_5     # Best accuracy

# Multilingual (768 dims)
SentenceTransformerModels.PARAPHRASE_MULTILINGUAL_MPNET_BASE_V2
```

**Methods:**

- `get_info(model_name: str) -> dict` - Returns model metadata (dims, speed, quality, use_case)

### DocumentChunker

**Purpose**: Chunks Wikipedia documents using section structure and paragraph boundaries.

**Constructor:**

```python
DocumentChunker(
    target_words: int = 400,
    max_words: int = 600,
    min_words: int = 50
)
```

**Methods:**

- `chunk_text(text, source_file, metadata) -> List[Chunk]`

### DocumentIndexer

**Purpose**: Indexes Wikipedia documents by chunking and embedding.

**Constructor:**

```python
DocumentIndexer(
    embedding_provider: EmbeddingProvider,
    target_words: int = 400,
    max_words: int = 600,
    min_words: int = 50,
    batch_size: int = 32
)
```

**Methods:**

- `index_document(filepath, collection_name, chroma_db_path, verbose=True) -> Dict`

### QueryOrchestrator

**Purpose**: Orchestrates RAG queries by coordinating retrieval strategies.

**Constructor:**

```python
QueryOrchestrator(
    collection_name: str = "wikipedia",
    chroma_db_path: str = ".chroma",
    embedding_provider: Optional[EmbeddingProvider] = None
)
```

**Methods:**

- `load(verbose=True)` - Loads searchers and models
- `query(user_query, top_k=5, filters=None, strategy="semantic") -> Dict`
- `format_results(query, results, max_content_length=None) -> str`

### SemanticSearcher

**Purpose**: Searches indexed documents using semantic similarity via ChromaDB.

**Constructor:**

```python
SemanticSearcher(
    collection_name: str,
    chroma_db_path: str,
    embedding_provider: EmbeddingProvider
)
```

**Methods:**

- `load(verbose=True)` - Loads ChromaDB collection
- `search(query, top_k=5) -> List[Tuple[Dict, float]]`
- `format_results(query, results, max_content_length=None) -> str`

## MCP Server

The MCP (Model Context Protocol) server exposes semantic search to LLMs like Claude.

See [CLAUDE_DESKTOP_SETUP.md](CLAUDE_DESKTOP_SETUP.md) for complete setup instructions.

**Quick setup:**

```bash
# 1. Install
uv pip install -e ".[mcp]"

# 2. Configure Claude Desktop
# Edit: ~/Library/Application Support/Claude/claude_desktop_config.json
{
  "mcpServers": {
    "semantic-search": {
      "command": "/absolute/path/to/.venv/bin/python",
      "args": ["-m", "semantic_search.mcp_server"],
      "cwd": "/absolute/path/to/project"
    }
  }
}

# 3. Restart Claude Desktop
```

**Usage in Claude:**

Once configured, Claude can search your Wikipedia index:

> "Search the Leslie Cheung index for information about his films"

Claude will use the `semantic_search` tool automatically.

## Development

### Project Structure

The project follows a clean organization with core library code in `src/semantic_search/`, utility scripts in `scripts/`, and documentation in `docs/`. See the root README for the complete directory tree.

### Adding a New Wikipedia Article

1. **Edit the fetcher:**

   ```python
   # scripts/wiki_text_process.py, line 144
   title = "Albert_Einstein"  # Change this
   ```

2. **Fetch and clean:**

   ```bash
   python scripts/wiki_text_process.py
   ```

3. **Index:**

   ```bash
   semantic-index data/Albert_Einstein_cleaned.txt \
     --collection einstein \
     --chroma-db .chroma
   ```

4. **Search:**
   ```bash
   semantic-search --collection einstein --chroma-db .chroma
   ```

### Tuning Chunking Parameters

**Target Words (`--words`)**:

- **200-300** - Smaller chunks, more precise retrieval

  - Use for: Q&A, specific facts
  - More chunks per section (when sections are large)

- **400** - Balanced (default)

  - Use for: General purpose
  - Good balance between precision and context

- **600-800** - Larger chunks, more context
  - Use for: Summarization, broader understanding
  - Fewer chunks, more complete sections

**Max Words (`--max-words`)**:

- **400** - Force splits more aggressively

  - Creates smaller, more focused chunks

- **600** - Balanced (default)

  - Allows reasonable section sizes

- **800-1000** - Allow larger sections
  - Keeps more context together
  - Useful for long narrative sections

### Testing

```bash
# Test indexing
semantic-index --words 400 --max-words 600

# Test search
echo "Who is Leslie Cheung?" | semantic-search

# Test Python API
python -c "
from semantic_search import QueryOrchestrator
orchestrator = QueryOrchestrator(collection_name='wikipedia', chroma_db_path='.chroma')
orchestrator.load()
result = orchestrator.query('films', top_k=3)
print(len(result['results']), 'results found')
"

# Test different embedding models
python -c "
from semantic_search import SentenceTransformerModels
info = SentenceTransformerModels.get_info(
    SentenceTransformerModels.BGE_LARGE_EN_V1_5
)
print(f'BGE-Large: {info}')
"
```

## Resources

- [Sentence Transformers Documentation](https://www.sbert.net/)
- [all-MiniLM-L6-v2 Model Card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Model Context Protocol](https://modelcontextprotocol.io/)
- [Installation Guide](INSTALLATION.md)
- [Claude Desktop Setup](CLAUDE_DESKTOP_SETUP.md)

## License

MIT
