# Semantic Search Engine

A personal semantic search system built with sentence transformers for searching through notes, documentation, and blog posts using natural language queries.

## Features

- **Semantic Search**: Find documents by meaning, not just keywords
- **Efficient Caching**: Embeddings are computed once and cached to disk
- **GPU Support**: Optimized for Apple Silicon (MPS) and CPU
- **Type-Safe**: Full type hints and dataclass-based architecture
- **Production-Ready**: Pre-commit hooks with black, isort, and conventional commits

## Quick Start

### Installation

```bash
# Create virtual environment
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
uv pip install -U sentence-transformers
```

### Basic Usage

```python
from main import semantic_search, SearchParams
from sentence_transformers import SentenceTransformer

# Load model and embeddings
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# Search
results = semantic_search(SearchParams(
    query="how to fix a car",
    documents=documents,
    doc_embeddings=embeddings,
    model=model,
    top_k=3
))

for doc, score in results:
    print(f"[{score:.3f}] {doc}")
```

### Run Demo

```bash
python main.py
```

### Run Benchmark

Compare CPU vs MPS (Apple Silicon GPU) performance:

```bash
python benchmark.py
```

## How It Works

### 1. Document Embedding

Documents are converted to 384-dimensional vectors using the `all-MiniLM-L6-v2` model:

```python
doc_embeddings = model.encode(
    documents,
    convert_to_numpy=True,
    normalize_embeddings=True
)
```

### 2. Semantic Search

Query is embedded and compared using cosine similarity:

```python
query_embedding = model.encode(query, normalize_embeddings=True)
scores = doc_embeddings @ query_embedding  # Dot product = cosine similarity
```

### 3. Top-K Retrieval

Results are ranked by similarity score:

```python
top_indices = np.argsort(scores)[::-1][:top_k]
```

## Project Structure

```
.
├── main.py              # Main semantic search implementation
├── benchmark.py         # Performance benchmarking script
├── plan.md             # Project roadmap and implementation plan
├── notes.md            # Technical notes on cosine similarity
├── rag.md              # RAG implementation guide
├── .gitignore          # Git ignore rules
├── .gitlint            # Commit message linting rules
└── .pre-commit-config.yaml  # Pre-commit hooks configuration
```

## Technical Details

### Model

- **Name**: `sentence-transformers/all-MiniLM-L6-v2`
- **Dimensions**: 384
- **Speed**: Fast inference (~2ms per sentence on M1)
- **Quality**: Good for general-purpose semantic search

### Caching

Embeddings are cached in `doc_embeddings.pkl`:
- **First run**: Computes and saves embeddings (~2 seconds)
- **Subsequent runs**: Loads from cache (~0.01 seconds)
- **Auto-refresh**: Re-embeds if documents change

### Performance

Benchmark results on Apple M1:
```
cpu: 1.23s
mps: 0.45s  (2.7x faster)
```

## Development

### Pre-commit Hooks

Installed hooks:
- **black**: Code formatting
- **isort**: Import sorting
- **gitlint**: Commit message linting
- **trailing-whitespace**: Remove trailing spaces
- **check-yaml**: Validate YAML files

### Commit Message Format

Follow conventional commits:
```
feat: add document indexing
fix: handle empty documents
docs: update README
refactor: use dataclass for params
test: add similarity tests
chore: update dependencies
```

### Running Tests

```bash
# Format code
black .
isort .

# Run pre-commit checks
pre-commit run --all-files
```

## Roadmap

See [plan.md](plan.md) for the full implementation roadmap.

### Phase 1: Data Indexing ✅
- [x] Basic semantic search
- [x] Embeddings caching
- [x] Type hints and documentation
- [ ] File scanning from directories
- [ ] Document chunking for long files

### Phase 2: Vector Database
- [ ] Integrate FAISS or ChromaDB
- [ ] Batch processing for large datasets
- [ ] Incremental updates

### Phase 3: RAG Integration
- [ ] LLM integration (OpenAI/Anthropic)
- [ ] Context preparation
- [ ] Source citation

## License

MIT

## Resources

- [Sentence Transformers Documentation](https://www.sbert.net/)
- [all-MiniLM-L6-v2 Model Card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Cosine Similarity Explained](notes.md)
- [RAG Implementation Guide](rag.md)
