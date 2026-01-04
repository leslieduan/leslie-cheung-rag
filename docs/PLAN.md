# Leslie RAG System - Improvement Plan & Future Roadmap

**Last Updated:** 2026-01-04
**Project Version:** 0.1.0
**Status:** Active Development

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Current State Assessment](#current-state-assessment)
3. [Priority Matrix](#priority-matrix)
4. [Detailed Improvement Plans](#detailed-improvement-plans)
5. [Future Features Roadmap](#future-features-roadmap)
6. [Technical Debt](#technical-debt)
7. [Performance Optimizations](#performance-optimizations)
8. [Infrastructure & DevOps](#infrastructure--devops)
9. [Research & Experimental](#research--experimental)
10. [Long-Term Vision](#long-term-vision)

---

## Executive Summary

### System Strengths ✅
- **Excellent architecture** with clean separation of concerns
- **Pluggable design** via Strategy pattern for embedding providers
- **Production-quality code** with type hints and documentation
- **Innovative chunking** using structure-based approach with overlap
- **Multiple interfaces** (CLI, Python API, MCP server)

### Critical Gaps 🚨
- **Zero test coverage** - highest risk for production
- **Poor error handling** - bare except blocks, no logging
- **Limited observability** - hard to debug in production
- **Configuration rigidity** - no environment variable support
- **Performance bottlenecks** - single-threaded, memory-inefficient

### Improvement Strategy
Focus on **production readiness** first (testing, logging, error handling), then **performance & features**.

---

## Current State Assessment

### Code Metrics
- **Total LOC:** ~1,814 lines (excluding tests)
- **Files:** 9 core modules + 3 scripts
- **Dependencies:** 5 core + 1 optional (mcp)
- **Test Coverage:** 0%
- **Documentation:** Excellent (README + API docs)

### Architecture Quality: B+

| Category | Score | Notes |
|----------|-------|-------|
| Separation of Concerns | A+ | Clean layering, single responsibility |
| Extensibility | A | Strategy pattern, dependency injection |
| Code Quality | A | Readable, DRY, type hints |
| Testing | F | No tests whatsoever |
| Error Handling | C- | Bare excepts, no logging |
| Performance | B- | Single-threaded, memory-bound |
| Configuration | B- | Good constants, no env vars |
| Observability | D | Print statements only |

---

## Priority Matrix

### P0 - Critical (Complete Before Production) 🔴

These items are **blockers for production use** and should be addressed immediately:

1. **Testing Framework** (3-5 days)
2. **Structured Logging** (1 day)
3. **Error Handling Improvements** (4 hours)
4. **Environment Configuration** (1 day)

**Total Effort:** ~1 week
**Impact:** Critical for reliability and debuggability

### P1 - High Priority (Production Hardening) 🟡

These improve **robustness and scalability**:

5. **Checkpointing & Resume** (2 days)
6. **Repository Pattern for Vector DB** (3 days)
7. **Query Result Caching** (1 day)
8. **Async Search Support** (2 days)
9. **Metadata Filtering** (1 day)

**Total Effort:** ~2 weeks
**Impact:** High for production deployment

### P2 - Medium Priority (Feature Enhancement) 🟢

These add **new capabilities** and improve UX:

10. **Hybrid Search (Semantic + BM25)** (3-4 days)
11. **Reranking Pipeline** (2-3 days)
12. **REST API Server** (3-4 days)
13. **Web UI Dashboard** (5-7 days)
14. **Configuration Profiles** (1 day)
15. **Batch API for Programmatic Use** (2 days)

**Total Effort:** ~3-4 weeks
**Impact:** Medium for user experience

### P3 - Nice to Have (Polish & Innovation) 🔵

These are **experimental or low-priority**:

16. **Multi-Tenancy Support** (5 days)
17. **GraphRAG Integration** (7-10 days)
18. **Query Expansion** (2 days)
19. **Agentic Retrieval** (5-7 days)
20. **Evaluation Framework** (3 days)

**Total Effort:** ~5-6 weeks
**Impact:** Low to medium

---

## Detailed Improvement Plans

### P0 - Critical Improvements

#### 1. Testing Framework ⚡ HIGHEST PRIORITY

**Problem:** Zero test coverage creates high regression risk.

**Goal:** Achieve 80%+ code coverage with unit + integration tests.

**Implementation Plan:**

```
tests/
├── unit/
│   ├── test_chunker.py           # Boundary cases, overlap logic
│   ├── test_embeddings.py        # Mock providers
│   ├── test_indexer.py           # File validation, batching
│   ├── test_searcher.py          # Search ranking
│   └── test_orchestrator.py      # Query coordination
├── integration/
│   ├── test_index_search.py      # End-to-end RAG
│   ├── test_mcp_server.py        # Protocol compliance
│   ├── test_cli.py               # CLI workflows
│   └── test_multi_source.py      # Wikipedia + PDF indexing
├── fixtures/
│   ├── sample_wiki.md            # Test Wikipedia content
│   ├── sample_pdf.md             # Test PDF content
│   ├── expected_chunks.json      # Golden chunking outputs
│   └── mock_embeddings.npy       # Mock embedding vectors
└── conftest.py                    # Shared fixtures
```

**Key Test Cases:**

**Chunker:**
- Empty documents
- Documents with no headings
- Tiny sections (<50 words)
- Huge sections (>1000 words)
- Overlap validation (exactly 50 words)
- Metadata preservation

**Indexer:**
- Invalid file paths
- Missing required fields
- Append vs. overwrite modes
- Batch processing
- Multiple files with same name

**Searcher:**
- Dimension mismatch (index vs. search)
- Empty collections
- Top-k edge cases (k=0, k>collection_size)

**MCP Server:**
- Protocol compliance
- Error responses
- Graceful shutdown

**Tools:**
- `pytest` - Test runner
- `pytest-cov` - Coverage reporting
- `pytest-mock` - Mocking framework
- `hypothesis` - Property-based testing

**Acceptance Criteria:**
- ✅ 80%+ line coverage
- ✅ All critical paths tested
- ✅ CI/CD integration (GitHub Actions)
- ✅ Coverage reports in PRs

**Estimated Effort:** 3-5 days
**Owner:** TBD

---

#### 2. Structured Logging

**Problem:** Print statements make production debugging impossible.

**Goal:** Replace all `print()` with structured logging framework.

**Implementation:**

```python
# src/semantic_search/logging_config.py
import logging
import json
from datetime import datetime

class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
        }

        # Add context if available
        if hasattr(record, "context"):
            log_data["context"] = record.context

        return json.dumps(log_data)

def setup_logging(level=logging.INFO):
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())

    logger = logging.getLogger("semantic_search")
    logger.addHandler(handler)
    logger.setLevel(level)

    return logger
```

**Usage Example:**

```python
# Before
print(f"📚 Indexing {num_files} files")

# After
logger.info(
    "Starting indexing operation",
    extra={"context": {
        "num_files": num_files,
        "collection": collection_name,
        "mode": "append" if append else "overwrite"
    }}
)
```

**Log Levels:**
- **DEBUG:** Detailed function calls, parameter values
- **INFO:** Major operations (indexing started, search completed)
- **WARNING:** Degraded performance, fallback behavior
- **ERROR:** Operation failures, retries
- **CRITICAL:** System failures, data corruption

**Features:**
- Contextual logging (request IDs, user IDs)
- Log sampling for high-volume operations
- Environment-based log level (dev=DEBUG, prod=WARNING)
- Integration with log aggregation (Datadog, CloudWatch)

**Estimated Effort:** 1 day
**Owner:** TBD

---

#### 3. Error Handling Improvements

**Problem:** Bare `except:` blocks hide errors, no retry logic.

**Goal:** Robust error handling with specific exceptions and retries.

**Implementation:**

**1. Replace Bare Excepts:**

```python
# Before (BAD)
try:
    client.delete_collection(name=collection_name)
except:
    pass  # ❌ Silently swallows ALL exceptions

# After (GOOD)
try:
    client.delete_collection(name=collection_name)
except chromadb.errors.CollectionNotFound:
    logger.info(f"Collection {collection_name} doesn't exist, skipping delete")
except chromadb.errors.ChromaDBError as e:
    logger.error(f"ChromaDB error during delete: {e}")
    raise
except Exception as e:
    logger.exception(f"Unexpected error deleting collection: {e}")
    raise
```

**2. Add Retry Logic:**

```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True
)
def embed_with_retry(self, texts: List[str]) -> np.ndarray:
    """Embed texts with exponential backoff retry."""
    try:
        return self.client.embeddings.create(input=texts, model=self.model_name)
    except openai.RateLimitError as e:
        logger.warning(f"OpenAI rate limit hit, retrying: {e}")
        raise  # Retry
    except openai.APIError as e:
        logger.error(f"OpenAI API error: {e}")
        raise  # Retry
```

**3. Custom Exception Hierarchy:**

```python
# src/semantic_search/exceptions.py

class SemanticSearchError(Exception):
    """Base exception for semantic search errors."""
    pass

class IndexingError(SemanticSearchError):
    """Raised when indexing fails."""
    pass

class SearchError(SemanticSearchError):
    """Raised when search fails."""
    pass

class EmbeddingError(SemanticSearchError):
    """Raised when embedding generation fails."""
    pass

class ConfigurationError(SemanticSearchError):
    """Raised when configuration is invalid."""
    pass

class DimensionMismatchError(SearchError):
    """Raised when embedding dimensions don't match."""
    def __init__(self, expected, actual):
        self.expected = expected
        self.actual = actual
        super().__init__(f"Dimension mismatch: expected {expected}, got {actual}")
```

**4. Validation Functions:**

```python
def validate_embedding_dimension(self, query_dim: int):
    """Validate query embedding matches collection."""
    collection_dim = int(self.collection.metadata.get("embedding_dim"))
    if query_dim != collection_dim:
        raise DimensionMismatchError(
            expected=collection_dim,
            actual=query_dim
        )
```

**Estimated Effort:** 4 hours
**Owner:** TBD

---

#### 4. Environment Configuration

**Problem:** No .env support, API keys hardcoded.

**Goal:** Flexible configuration via environment variables.

**Implementation:**

**1. Add python-dotenv:**

```bash
uv pip install python-dotenv pydantic-settings
```

**2. Create Configuration Schema:**

```python
# src/semantic_search/config.py

from pydantic_settings import BaseSettings
from pydantic import Field, validator
from typing import Optional, List

class Settings(BaseSettings):
    """Application settings with environment variable support."""

    # ChromaDB
    chroma_db_path: str = Field(default=".chroma", env="CHROMA_DB_PATH")
    collection_name: str = Field(default="leslie_knowledge", env="COLLECTION_NAME")

    # Chunking
    target_words: int = Field(default=400, env="TARGET_WORDS")
    max_words: int = Field(default=600, env="MAX_WORDS")
    min_words: int = Field(default=50, env="MIN_WORDS")
    overlap_words: int = Field(default=50, env="OVERLAP_WORDS")

    # Embedding Provider
    embedding_provider: str = Field(default="sentencetransformer", env="EMBEDDING_PROVIDER")
    embedding_model: str = Field(default="BAAI/bge-large-en-v1.5", env="EMBEDDING_MODEL")
    batch_size: int = Field(default=32, env="BATCH_SIZE")

    # OpenAI (optional)
    openai_api_key: Optional[str] = Field(default=None, env="OPENAI_API_KEY")

    # Logging
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    log_format: str = Field(default="json", env="LOG_FORMAT")  # json or text

    # Performance
    enable_caching: bool = Field(default=True, env="ENABLE_CACHING")
    cache_ttl: int = Field(default=3600, env="CACHE_TTL")  # seconds

    @validator("max_words")
    def max_greater_than_target(cls, v, values):
        if "target_words" in values and v < values["target_words"]:
            raise ValueError("max_words must be >= target_words")
        return v

    @validator("log_level")
    def valid_log_level(cls, v):
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in valid_levels:
            raise ValueError(f"log_level must be one of {valid_levels}")
        return v.upper()

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False

# Global settings instance
settings = Settings()
```

**3. Example .env File:**

```bash
# .env.example

# ChromaDB Configuration
CHROMA_DB_PATH=.chroma
COLLECTION_NAME=leslie_knowledge

# Chunking Parameters
TARGET_WORDS=400
MAX_WORDS=600
MIN_WORDS=50
OVERLAP_WORDS=50

# Embedding Provider
EMBEDDING_PROVIDER=sentencetransformer  # or openai
EMBEDDING_MODEL=BAAI/bge-large-en-v1.5
BATCH_SIZE=32

# OpenAI API (if using OpenAI embeddings)
# OPENAI_API_KEY=sk-...

# Logging
LOG_LEVEL=INFO
LOG_FORMAT=json

# Performance
ENABLE_CACHING=true
CACHE_TTL=3600
```

**4. Usage in Code:**

```python
# Before
DEFAULT_TARGET_WORDS = 400

# After
from semantic_search.config import settings
target_words = settings.target_words
```

**Configuration Precedence:**
1. Explicit function parameters (highest priority)
2. Environment variables
3. .env file
4. Default values (lowest priority)

**Estimated Effort:** 1 day
**Owner:** TBD

---

### P1 - High Priority Improvements

#### 5. Checkpointing & Resume

**Problem:** If indexing fails at file 5/10, must restart from beginning.

**Goal:** Save progress and resume from last successful checkpoint.

**Implementation:**

```python
# src/semantic_search/checkpoint.py

import json
from pathlib import Path
from typing import Optional, Dict, List
from datetime import datetime

class IndexingCheckpoint:
    """Manages checkpointing for resumable indexing."""

    def __init__(self, checkpoint_dir: str = ".checkpoints"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)

    def save(self, job_id: str, state: Dict):
        """Save checkpoint state."""
        checkpoint_path = self.checkpoint_dir / f"{job_id}.json"
        state["last_updated"] = datetime.now().isoformat()

        with open(checkpoint_path, "w") as f:
            json.dump(state, f, indent=2)

        logger.debug(f"Saved checkpoint for job {job_id}")

    def load(self, job_id: str) -> Optional[Dict]:
        """Load checkpoint state."""
        checkpoint_path = self.checkpoint_dir / f"{job_id}.json"

        if not checkpoint_path.exists():
            return None

        with open(checkpoint_path, "r") as f:
            state = json.load(f)

        logger.info(f"Loaded checkpoint for job {job_id}")
        return state

    def delete(self, job_id: str):
        """Delete checkpoint after successful completion."""
        checkpoint_path = self.checkpoint_dir / f"{job_id}.json"
        if checkpoint_path.exists():
            checkpoint_path.unlink()
            logger.debug(f"Deleted checkpoint for job {job_id}")

# Updated indexer.py

def index_document(
    self,
    files: list[dict],
    collection_name: str = DEFAULT_COLLECTION_NAME,
    chroma_db_path: str = DEFAULT_CHROMA_DB_PATH,
    append: bool = False,
    verbose: bool = True,
    resume: bool = True,  # NEW
    job_id: Optional[str] = None,  # NEW
) -> Dict:
    """Index with checkpointing support."""

    # Initialize checkpoint manager
    checkpoint = IndexingCheckpoint()

    # Generate job ID if not provided
    if job_id is None:
        job_id = f"{collection_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Load checkpoint if resuming
    state = None
    if resume:
        state = checkpoint.load(job_id)

    if state:
        logger.info(f"Resuming from checkpoint: {state['files_processed']}/{len(files)} files")
        processed_files = set(state["processed_files"])
    else:
        logger.info("Starting fresh indexing job")
        processed_files = set()

    try:
        for idx, file_info in enumerate(files):
            file_path = file_info["filepath"]

            # Skip already processed files
            if file_path in processed_files:
                logger.debug(f"Skipping already processed file: {file_path}")
                continue

            # Process file
            chunks = self._process_file(file_info)
            embeddings = self.embedding_provider.embed([c.content for c in chunks])
            self._save_to_chroma(chunks, embeddings, collection_name, chroma_db_path)

            # Save checkpoint
            processed_files.add(file_path)
            checkpoint.save(job_id, {
                "job_id": job_id,
                "collection_name": collection_name,
                "files_processed": len(processed_files),
                "total_files": len(files),
                "processed_files": list(processed_files),
            })

        # Success - delete checkpoint
        checkpoint.delete(job_id)
        logger.info("Indexing completed successfully")

    except Exception as e:
        logger.error(f"Indexing failed at file {file_path}: {e}")
        logger.info(f"Checkpoint saved. Resume with job_id='{job_id}'")
        raise
```

**CLI Integration:**

```bash
# First run - fails at file 5
semantic-index --files data/files.json --job-id my_job

# Resume from checkpoint
semantic-index --resume --job-id my_job
```

**Estimated Effort:** 2 days
**Owner:** TBD

---

#### 6. Repository Pattern for Vector DB

**Problem:** ChromaDB is tightly coupled throughout codebase.

**Goal:** Abstract vector database operations to enable swapping backends.

**Implementation:**

```python
# src/semantic_search/repositories.py

from abc import ABC, abstractmethod
from typing import List, Dict, Tuple
import numpy as np

class VectorRepository(ABC):
    """Abstract interface for vector database operations."""

    @abstractmethod
    def create_collection(self, name: str, metadata: Dict) -> None:
        """Create a new collection."""
        pass

    @abstractmethod
    def delete_collection(self, name: str) -> None:
        """Delete a collection."""
        pass

    @abstractmethod
    def add_vectors(
        self,
        collection: str,
        vectors: np.ndarray,
        documents: List[str],
        metadatas: List[Dict],
        ids: List[str],
    ) -> None:
        """Add vectors to collection."""
        pass

    @abstractmethod
    def search(
        self,
        collection: str,
        query_vector: np.ndarray,
        top_k: int,
        filters: Optional[Dict] = None,
    ) -> List[Tuple[Dict, float]]:
        """Search for similar vectors."""
        pass

    @abstractmethod
    def get_collection_info(self, name: str) -> Dict:
        """Get collection metadata and stats."""
        pass


class ChromaRepository(VectorRepository):
    """ChromaDB implementation."""

    def __init__(self, db_path: str):
        import chromadb
        self.client = chromadb.PersistentClient(path=db_path)

    def create_collection(self, name: str, metadata: Dict) -> None:
        try:
            self.client.delete_collection(name=name)
        except chromadb.errors.CollectionNotFound:
            pass

        self.client.create_collection(name=name, metadata=metadata)

    def add_vectors(self, collection, vectors, documents, metadatas, ids):
        coll = self.client.get_collection(collection)
        coll.add(
            embeddings=vectors.tolist(),
            documents=documents,
            metadatas=metadatas,
            ids=ids,
        )

    def search(self, collection, query_vector, top_k, filters=None):
        coll = self.client.get_collection(collection)
        results = coll.query(
            query_embeddings=[query_vector.tolist()],
            n_results=top_k,
            where=filters,  # Metadata filtering
        )

        # Convert to standard format
        return self._parse_results(results)


class PineconeRepository(VectorRepository):
    """Pinecone implementation (future)."""

    def __init__(self, api_key: str, environment: str):
        import pinecone
        pinecone.init(api_key=api_key, environment=environment)
        self.client = pinecone

    # Implement all abstract methods...


class WeaviateRepository(VectorRepository):
    """Weaviate implementation (future)."""

    def __init__(self, url: str):
        import weaviate
        self.client = weaviate.Client(url)

    # Implement all abstract methods...
```

**Factory Pattern:**

```python
# src/semantic_search/repositories.py

def create_vector_repository(
    backend: str = "chromadb",
    **kwargs
) -> VectorRepository:
    """Factory function for vector repositories."""

    repositories = {
        "chromadb": ChromaRepository,
        "pinecone": PineconeRepository,
        "weaviate": WeaviateRepository,
    }

    if backend not in repositories:
        raise ValueError(f"Unknown backend: {backend}")

    return repositories[backend](**kwargs)
```

**Usage:**

```python
# Easy to swap backends via configuration
from semantic_search.repositories import create_vector_repository

repo = create_vector_repository(
    backend=settings.vector_db_backend,  # "chromadb" or "pinecone"
    db_path=settings.chroma_db_path,
)

repo.add_vectors(collection, vectors, documents, metadatas, ids)
results = repo.search(collection, query_vector, top_k=5)
```

**Benefits:**
- Swap vector databases without changing business logic
- Easier testing (mock repository)
- Backend-specific optimizations
- Multi-cloud support

**Estimated Effort:** 3 days
**Owner:** TBD

---

#### 7. Query Result Caching

**Problem:** Repeated queries re-embed and re-search.

**Goal:** Cache query embeddings and search results.

**Implementation:**

```python
# src/semantic_search/cache.py

from functools import lru_cache
from typing import List, Tuple, Dict, Optional
import hashlib
import time
import numpy as np

class QueryCache:
    """LRU cache for query embeddings and search results."""

    def __init__(self, max_size: int = 1000, ttl: int = 3600):
        """
        Args:
            max_size: Maximum number of cached queries
            ttl: Time-to-live in seconds
        """
        self.max_size = max_size
        self.ttl = ttl
        self._embedding_cache: Dict[str, Tuple[np.ndarray, float]] = {}
        self._result_cache: Dict[str, Tuple[List, float]] = {}

    def _make_key(self, query: str, **kwargs) -> str:
        """Create cache key from query and parameters."""
        key_str = f"{query}:{sorted(kwargs.items())}"
        return hashlib.md5(key_str.encode()).hexdigest()

    def get_embedding(self, query: str) -> Optional[np.ndarray]:
        """Get cached query embedding."""
        key = self._make_key(query)

        if key in self._embedding_cache:
            embedding, timestamp = self._embedding_cache[key]

            # Check TTL
            if time.time() - timestamp < self.ttl:
                logger.debug(f"Cache hit for embedding: {query[:50]}")
                return embedding
            else:
                # Expired
                del self._embedding_cache[key]

        return None

    def set_embedding(self, query: str, embedding: np.ndarray):
        """Cache query embedding."""
        key = self._make_key(query)

        # Evict oldest if at capacity
        if len(self._embedding_cache) >= self.max_size:
            oldest_key = min(self._embedding_cache, key=lambda k: self._embedding_cache[k][1])
            del self._embedding_cache[oldest_key]

        self._embedding_cache[key] = (embedding, time.time())

    def get_results(self, query: str, top_k: int, filters: Dict = None) -> Optional[List]:
        """Get cached search results."""
        key = self._make_key(query, top_k=top_k, filters=filters)

        if key in self._result_cache:
            results, timestamp = self._result_cache[key]

            if time.time() - timestamp < self.ttl:
                logger.debug(f"Cache hit for results: {query[:50]}")
                return results
            else:
                del self._result_cache[key]

        return None

    def set_results(self, query: str, top_k: int, results: List, filters: Dict = None):
        """Cache search results."""
        key = self._make_key(query, top_k=top_k, filters=filters)

        if len(self._result_cache) >= self.max_size:
            oldest_key = min(self._result_cache, key=lambda k: self._result_cache[k][1])
            del self._result_cache[oldest_key]

        self._result_cache[key] = (results, time.time())

    def clear(self):
        """Clear all caches."""
        self._embedding_cache.clear()
        self._result_cache.clear()
        logger.info("Cache cleared")

    def stats(self) -> Dict:
        """Get cache statistics."""
        return {
            "embedding_cache_size": len(self._embedding_cache),
            "result_cache_size": len(self._result_cache),
            "max_size": self.max_size,
            "ttl": self.ttl,
        }


# Integration in searcher.py

class SemanticSearcher:
    def __init__(self, ..., enable_cache: bool = True):
        ...
        self.cache = QueryCache() if enable_cache else None

    def search(self, query: str, top_k: int = 5):
        # Check cache first
        if self.cache:
            cached_results = self.cache.get_results(query, top_k)
            if cached_results is not None:
                return cached_results

        # Cache miss - check embedding cache
        if self.cache:
            query_embedding = self.cache.get_embedding(query)
        else:
            query_embedding = None

        # Embed if not cached
        if query_embedding is None:
            query_embedding = self.embedding_provider.embed([query])[0]
            if self.cache:
                self.cache.set_embedding(query, query_embedding)

        # Search
        results = self._search_chromadb(query_embedding, top_k)

        # Cache results
        if self.cache:
            self.cache.set_results(query, top_k, results)

        return results
```

**CLI Integration:**

```bash
# Clear cache
semantic-search --clear-cache

# Disable cache
semantic-search --no-cache
```

**Estimated Effort:** 1 day
**Owner:** TBD

---

#### 8. Async Search Support

**Problem:** MCP server handles one query at a time, blocking.

**Goal:** Enable concurrent query processing.

**Implementation:**

```python
# src/semantic_search/async_searcher.py

import asyncio
from typing import List, Dict
import numpy as np

class AsyncSemanticSearcher:
    """Async version of SemanticSearcher for concurrent queries."""

    def __init__(self, collection_name, chroma_db_path, embedding_provider):
        self.collection_name = collection_name
        self.chroma_db_path = chroma_db_path
        self.embedding_provider = embedding_provider
        self.collection = None
        self._lock = asyncio.Lock()

    async def load(self):
        """Load ChromaDB collection (async I/O)."""
        async with self._lock:
            # ChromaDB is sync, run in executor
            loop = asyncio.get_event_loop()
            self.collection = await loop.run_in_executor(
                None,
                self._load_collection
            )

    def _load_collection(self):
        """Sync helper for loading collection."""
        import chromadb
        client = chromadb.PersistentClient(path=self.chroma_db_path)
        return client.get_collection(name=self.collection_name)

    async def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Async search."""
        # Embed query (potentially slow, run in executor)
        loop = asyncio.get_event_loop()
        query_embedding = await loop.run_in_executor(
            None,
            self.embedding_provider.embed,
            [query]
        )

        # Search ChromaDB (sync operation in executor)
        results = await loop.run_in_executor(
            None,
            self._search_sync,
            query_embedding[0],
            top_k
        )

        return results

    def _search_sync(self, query_embedding, top_k):
        """Sync search helper."""
        chroma_results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )
        return self._parse_results(chroma_results)

    async def batch_search(self, queries: List[str], top_k: int = 5) -> List[List[Dict]]:
        """Search multiple queries concurrently."""
        tasks = [self.search(query, top_k) for query in queries]
        return await asyncio.gather(*tasks)


# Updated MCP server with async support

@app.list_tools()
async def list_tools() -> list[types.Tool]:
    """List available tools."""
    return [
        types.Tool(
            name="semantic_search",
            description="Search Leslie Cheung knowledge base",
            inputSchema={...}
        )
    ]

@app.call_tool()
async def call_tool(
    name: str,
    arguments: dict,
) -> list[types.TextContent]:
    """Handle tool calls asynchronously."""
    if name == "semantic_search":
        query = arguments["query"]
        top_k = arguments.get("top_k", 5)

        # Async search
        results = await searcher.search(query, top_k)

        formatted = format_results(query, results)
        return [types.TextContent(type="text", text=formatted)]
```

**Benefits:**
- Handle multiple concurrent Claude Desktop requests
- Better UX for batch queries
- Preparation for REST API server

**Estimated Effort:** 2 days
**Owner:** TBD

---

#### 9. Metadata Filtering

**Problem:** Cannot filter by source_type, date, or custom metadata.

**Goal:** Enable natural language filter extraction and metadata-based filtering.

**Implementation:**

```python
# src/semantic_search/filters.py

from typing import Dict, Optional, List
import re
from datetime import datetime

class FilterExtractor:
    """Extract metadata filters from natural language queries."""

    def extract(self, query: str) -> Tuple[str, Optional[Dict]]:
        """
        Extract filters from query.

        Returns:
            (cleaned_query, filters_dict)
        """
        filters = {}
        cleaned_query = query

        # Extract source type filters
        # "movies from wikipedia" → source_type="wikipedia"
        if match := re.search(r'\b(?:from|in)\s+(wikipedia|pdf|web)\b', query, re.I):
            filters["source_type"] = match.group(1).lower()
            cleaned_query = re.sub(match.group(0), "", cleaned_query)

        # Extract date filters
        # "after 2000" → year > 2000
        if match := re.search(r'\bafter\s+(\d{4})\b', query):
            filters["year"] = {"$gt": int(match.group(1))}
            cleaned_query = re.sub(match.group(0), "", cleaned_query)

        # Extract chapter filters
        # "in early life" → chapter contains "Early Life"
        if match := re.search(r'\bin\s+(?:the\s+)?(["\']?)(.+?)\1\s+(?:chapter|section)\b', query, re.I):
            filters["chapter"] = {"$contains": match.group(2)}
            cleaned_query = re.sub(match.group(0), "", cleaned_query)

        # Clean up whitespace
        cleaned_query = re.sub(r'\s+', ' ', cleaned_query).strip()

        return cleaned_query, filters if filters else None


# Integration in orchestrator.py

class QueryOrchestrator:
    def __init__(self, ...):
        self.filter_extractor = FilterExtractor()

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        filters: Optional[Dict] = None,
        auto_extract_filters: bool = True,
    ) -> Dict:
        """
        Query with optional filter extraction.

        Args:
            query_text: Natural language query
            top_k: Number of results
            filters: Explicit metadata filters
            auto_extract_filters: Extract filters from query text
        """
        # Extract filters from query if enabled
        if auto_extract_filters and filters is None:
            cleaned_query, extracted_filters = self.filter_extractor.extract(query_text)
            logger.info(f"Extracted filters: {extracted_filters}")
        else:
            cleaned_query = query_text
            extracted_filters = filters

        # Search with filters
        results = self.searcher.search(
            cleaned_query,
            top_k=top_k,
            filters=extracted_filters
        )

        return {
            "query": query_text,
            "cleaned_query": cleaned_query,
            "filters": extracted_filters,
            "results": results,
        }
```

**Example Queries:**

```python
# Before
"What movies did Leslie Cheung act in?"  # Searches all sources

# After (with filter extraction)
"What movies from wikipedia did Leslie Cheung act in?"
# → Filters to source_type="wikipedia" only
# → Cleaned query: "What movies did Leslie Cheung act in?"

"Tell me about his early life in the biography"
# → Filters to chapter contains "Early Life", source_type="pdf"
```

**ChromaDB Filter Syntax:**

```python
filters = {
    "source_type": "wikipedia",  # Exact match
    "year": {"$gt": 2000},       # Greater than
    "chapter": {"$contains": "Early Life"},  # Contains
}
```

**Estimated Effort:** 1 day
**Owner:** TBD

---

### P2 - Medium Priority Features

#### 10. Hybrid Search (Semantic + BM25)

**Problem:** Pure semantic search misses exact keyword matches.

**Goal:** Combine semantic similarity with keyword relevance.

**Implementation:**

```python
# src/semantic_search/keyword_searcher.py

from rank_bm25 import BM25Okapi
from typing import List, Tuple, Dict
import numpy as np

class KeywordSearcher:
    """BM25-based keyword search."""

    def __init__(self):
        self.bm25 = None
        self.documents = None
        self.metadatas = None

    def index(self, documents: List[str], metadatas: List[Dict]):
        """Index documents for BM25 search."""
        # Tokenize documents
        tokenized_docs = [doc.lower().split() for doc in documents]

        # Build BM25 index
        self.bm25 = BM25Okapi(tokenized_docs)
        self.documents = documents
        self.metadatas = metadatas

        logger.info(f"Indexed {len(documents)} documents for keyword search")

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict, float]]:
        """Search using BM25."""
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = np.argsort(scores)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            chunk = {
                "content": self.documents[idx],
                "metadata": self.metadatas[idx],
            }
            score = scores[idx]
            results.append((chunk, float(score)))

        return results


# src/semantic_search/hybrid_searcher.py

class HybridSearcher:
    """Combines semantic and keyword search."""

    def __init__(
        self,
        semantic_searcher: SemanticSearcher,
        keyword_searcher: KeywordSearcher,
        semantic_weight: float = 0.7,
        keyword_weight: float = 0.3,
    ):
        """
        Args:
            semantic_weight: Weight for semantic scores (0-1)
            keyword_weight: Weight for keyword scores (0-1)
        """
        self.semantic_searcher = semantic_searcher
        self.keyword_searcher = keyword_searcher
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict, float]]:
        """Hybrid search with score fusion."""
        # Get semantic results
        semantic_results = self.semantic_searcher.search(query, top_k=top_k * 2)

        # Get keyword results
        keyword_results = self.keyword_searcher.search(query, top_k=top_k * 2)

        # Reciprocal Rank Fusion (RRF)
        return self._reciprocal_rank_fusion(
            semantic_results,
            keyword_results,
            k=top_k
        )

    def _reciprocal_rank_fusion(
        self,
        semantic_results: List[Tuple[Dict, float]],
        keyword_results: List[Tuple[Dict, float]],
        k: int = 60,  # RRF constant
    ) -> List[Tuple[Dict, float]]:
        """
        Combine results using Reciprocal Rank Fusion.

        RRF Score = sum(1 / (k + rank))
        """
        scores = {}

        # Score semantic results
        for rank, (chunk, _) in enumerate(semantic_results):
            chunk_id = chunk["metadata"]["chunk_index"]
            scores[chunk_id] = scores.get(chunk_id, 0) + self.semantic_weight / (k + rank + 1)

        # Score keyword results
        for rank, (chunk, _) in enumerate(keyword_results):
            chunk_id = chunk["metadata"]["chunk_index"]
            scores[chunk_id] = scores.get(chunk_id, 0) + self.keyword_weight / (k + rank + 1)

        # Sort by combined score
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

        # Retrieve chunks
        results = []
        for chunk_id in sorted_ids[:k]:
            # Find chunk in either result set
            chunk = self._find_chunk(chunk_id, semantic_results, keyword_results)
            results.append((chunk, scores[chunk_id]))

        return results
```

**Usage:**

```python
# In orchestrator
hybrid_searcher = HybridSearcher(
    semantic_searcher=semantic_searcher,
    keyword_searcher=keyword_searcher,
    semantic_weight=0.7,  # Favor semantic
    keyword_weight=0.3,
)

results = hybrid_searcher.search("Leslie Cheung movies 1990s", top_k=5)
```

**Benefits:**
- Better recall for specific terms (names, dates, titles)
- Semantic search for conceptual queries
- Tunable weights for different use cases

**Estimated Effort:** 3-4 days
**Owner:** TBD

---

#### 11. Reranking Pipeline

**Problem:** Initial retrieval ranking may not be optimal.

**Goal:** Rerank top results using cross-encoder for better precision.

**Implementation:**

```python
# src/semantic_search/reranker.py

from sentence_transformers import CrossEncoder
from typing import List, Tuple, Dict

class CrossEncoderReranker:
    """Rerank search results using cross-encoder."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Args:
            model_name: HuggingFace cross-encoder model
        """
        self.model = CrossEncoder(model_name)
        logger.info(f"Loaded reranker model: {model_name}")

    def rerank(
        self,
        query: str,
        results: List[Tuple[Dict, float]],
        top_k: Optional[int] = None,
    ) -> List[Tuple[Dict, float]]:
        """
        Rerank results using cross-encoder.

        Args:
            query: Original query
            results: Initial search results
            top_k: Number of results to return (default: same as input)

        Returns:
            Reranked results with new scores
        """
        if not results:
            return results

        # Prepare query-document pairs
        pairs = [(query, chunk["content"]) for chunk, _ in results]

        # Score with cross-encoder
        scores = self.model.predict(pairs)

        # Combine chunks with new scores
        reranked = [
            (chunk, float(score))
            for (chunk, _), score in zip(results, scores)
        ]

        # Sort by new scores
        reranked.sort(key=lambda x: x[1], reverse=True)

        # Return top-k
        if top_k is not None:
            reranked = reranked[:top_k]

        return reranked


# Integration in orchestrator

class QueryOrchestrator:
    def __init__(
        self,
        ...,
        enable_reranking: bool = False,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.enable_reranking = enable_reranking
        if enable_reranking:
            self.reranker = CrossEncoderReranker(reranker_model)

    def query(self, query_text: str, top_k: int = 5) -> Dict:
        # Initial retrieval (get more than top_k)
        initial_results = self.searcher.search(
            query_text,
            top_k=top_k * 3  # Retrieve 3x for reranking
        )

        # Rerank if enabled
        if self.enable_reranking:
            results = self.reranker.rerank(
                query_text,
                initial_results,
                top_k=top_k
            )
        else:
            results = initial_results[:top_k]

        return {"query": query_text, "results": results}
```

**Configuration:**

```python
# config.py
enable_reranking: bool = Field(default=False, env="ENABLE_RERANKING")
reranker_model: str = Field(
    default="cross-encoder/ms-marco-MiniLM-L-6-v2",
    env="RERANKER_MODEL"
)
```

**Performance Trade-off:**
- **Pros:** Significantly improves precision (+10-20% typically)
- **Cons:** Slower (cross-encoder is expensive, ~100ms per pair)
- **Recommendation:** Retrieve 3x top_k, rerank to top_k

**Estimated Effort:** 2-3 days
**Owner:** TBD

---

#### 12. REST API Server

**Problem:** Only CLI and MCP interfaces available.

**Goal:** HTTP REST API for programmatic access.

**Implementation:**

```python
# src/semantic_search/api.py

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import uvicorn

from .orchestrator import QueryOrchestrator
from .config import settings

app = FastAPI(
    title="Leslie RAG API",
    description="Semantic search API for Leslie Cheung knowledge base",
    version="0.1.0",
)

# Initialize orchestrator
orchestrator = QueryOrchestrator(
    collection_name=settings.collection_name,
    chroma_db_path=settings.chroma_db_path,
)


# Request/Response Models

class SearchRequest(BaseModel):
    """Search request body."""
    query: str = Field(..., description="Natural language query")
    top_k: int = Field(5, description="Number of results to return", ge=1, le=100)
    filters: Optional[Dict] = Field(None, description="Metadata filters")
    enable_reranking: bool = Field(False, description="Enable cross-encoder reranking")


class SearchResult(BaseModel):
    """Single search result."""
    content: str
    score: float
    metadata: Dict


class SearchResponse(BaseModel):
    """Search response."""
    query: str
    results: List[SearchResult]
    total_results: int
    filters_applied: Optional[Dict] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    collection: str
    num_chunks: int
    model: str


# Endpoints

@app.on_event("startup")
async def startup():
    """Load collection on startup."""
    orchestrator.load(verbose=False)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    metadata = orchestrator._get_search_metadata()

    return HealthResponse(
        status="ok",
        collection=metadata["collection_name"],
        num_chunks=metadata["num_chunks"],
        model=metadata["model"],
    )


@app.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    Search the knowledge base.

    Example:
        ```bash
        curl -X POST http://localhost:8000/search \\
          -H "Content-Type: application/json" \\
          -d '{"query": "Who is Leslie Cheung?", "top_k": 3}'
        ```
    """
    try:
        result = orchestrator.query(
            request.query,
            top_k=request.top_k,
            filters=request.filters,
        )

        # Format results
        formatted_results = [
            SearchResult(
                content=chunk["content"],
                score=score,
                metadata=chunk["metadata"],
            )
            for chunk, score in result["results"]
        ]

        return SearchResponse(
            query=request.query,
            results=formatted_results,
            total_results=len(formatted_results),
            filters_applied=request.filters,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/collections/{collection_name}/metadata")
async def get_collection_metadata(collection_name: str):
    """Get metadata about a collection."""
    # Implementation
    pass


@app.post("/index")
async def index_documents(files: List[Dict]):
    """
    Index new documents (admin endpoint).

    Requires authentication in production.
    """
    # Implementation with background tasks
    pass


# Run server

def start_server(host: str = "0.0.0.0", port: int = 8000):
    """Start API server."""
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    start_server()
```

**CLI Integration:**

```bash
# Start API server
semantic-api --host 0.0.0.0 --port 8000

# With authentication
semantic-api --api-key secret123
```

**Features:**
- RESTful API with OpenAPI docs
- Automatic API documentation at `/docs`
- CORS support for web clients
- Rate limiting (optional)
- API key authentication (optional)

**Estimated Effort:** 3-4 days
**Owner:** TBD

---

#### 13. Web UI Dashboard

**Problem:** CLI-only interface limits accessibility.

**Goal:** Web-based UI for searching and managing collections.

**Implementation Stack:**
- **Frontend:** React + TypeScript + Tailwind CSS
- **State Management:** React Query
- **API Client:** Axios
- **Deployment:** Vercel/Netlify

**Features:**

```
webapp/
├── src/
│   ├── components/
│   │   ├── SearchBar.tsx         # Main search input
│   │   ├── SearchResults.tsx     # Results list
│   │   ├── ResultCard.tsx        # Individual result
│   │   ├── FilterPanel.tsx       # Metadata filters
│   │   ├── CollectionStats.tsx   # Dashboard stats
│   │   └── IndexingForm.tsx      # Admin: Index new docs
│   ├── pages/
│   │   ├── Search.tsx            # Main search page
│   │   ├── Admin.tsx             # Admin dashboard
│   │   └── Settings.tsx          # Configuration
│   ├── api/
│   │   └── client.ts             # API client
│   └── App.tsx
```

**UI Mockup:**

```
┌─────────────────────────────────────────────────────────────┐
│  Leslie RAG - Semantic Search                     [Settings] │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ 🔍  What movies did Leslie Cheung act in?         │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                               │
│  Filters:  [All Sources ▼]  [All Chapters ▼]  [Clear]     │
│                                                               │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ 📄 Result 1                           Score: 0.92    │   │
│  │ ─────────────────────────────────────────────────   │   │
│  │ "Leslie Cheung starred in numerous films including   │   │
│  │  Farewell My Concubine (1993), Happy Together..."   │   │
│  │                                                       │   │
│  │ 📌 Source: Wikipedia | Chapter: Film Career         │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                               │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ 📄 Result 2                           Score: 0.87    │   │
│  │ ─────────────────────────────────────────────────   │   │
│  │ ...                                                  │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                               │
│  Stats: 847 chunks | BGE-Large-EN model | 2.3s             │
└─────────────────────────────────────────────────────────────┘
```

**Key Features:**
- Real-time search as you type
- Syntax highlighting for markdown
- Source highlighting (different colors for Wikipedia vs PDF)
- Exportable results (JSON, CSV)
- Admin panel for indexing
- Collection management
- Performance metrics

**Estimated Effort:** 5-7 days
**Owner:** TBD

---

#### 14. Configuration Profiles

**Problem:** Users must remember optimal parameter combinations.

**Goal:** Pre-configured profiles for common use cases.

**Implementation:**

```yaml
# config/profiles.yaml

profiles:
  # Fast, lightweight setup
  fast:
    embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: 64
    target_words: 300
    max_words: 500
    enable_caching: true
    enable_reranking: false
    description: "Fast searches with lower quality embeddings"

  # Balanced quality and speed
  balanced:
    embedding_model: "sentence-transformers/all-mpnet-base-v2"
    batch_size: 32
    target_words: 400
    max_words: 600
    enable_caching: true
    enable_reranking: false
    description: "Good quality with reasonable speed"

  # Highest quality, slower
  quality:
    embedding_model: "BAAI/bge-large-en-v1.5"
    batch_size: 16
    target_words: 500
    max_words: 800
    overlap_words: 75
    enable_caching: true
    enable_reranking: true
    reranker_model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
    description: "Best quality, slower indexing and search"

  # OpenAI-powered
  openai:
    embedding_provider: "openai"
    embedding_model: "text-embedding-3-large"
    batch_size: 100
    target_words: 500
    enable_caching: true
    enable_reranking: true
    description: "Cloud-based embeddings with high quality"

  # Multi-lingual support
  multilingual:
    embedding_model: "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    batch_size: 32
    target_words: 400
    description: "Support for multiple languages"
```

**Profile Manager:**

```python
# src/semantic_search/profiles.py

import yaml
from pathlib import Path
from typing import Dict, List
from pydantic import BaseModel

class Profile(BaseModel):
    """Configuration profile."""
    name: str
    description: str
    settings: Dict

class ProfileManager:
    """Manage configuration profiles."""

    def __init__(self, profiles_path: str = "config/profiles.yaml"):
        self.profiles_path = Path(profiles_path)
        self.profiles = self._load_profiles()

    def _load_profiles(self) -> Dict[str, Profile]:
        """Load profiles from YAML."""
        with open(self.profiles_path) as f:
            data = yaml.safe_load(f)

        profiles = {}
        for name, config in data["profiles"].items():
            profiles[name] = Profile(
                name=name,
                description=config.pop("description", ""),
                settings=config,
            )

        return profiles

    def get(self, name: str) -> Profile:
        """Get profile by name."""
        if name not in self.profiles:
            raise ValueError(f"Profile '{name}' not found. Available: {self.list()}")
        return self.profiles[name]

    def list(self) -> List[str]:
        """List available profiles."""
        return list(self.profiles.keys())

    def apply(self, name: str) -> Dict:
        """Apply profile and return settings."""
        profile = self.get(name)
        logger.info(f"Applied profile: {name} - {profile.description}")
        return profile.settings
```

**CLI Integration:**

```bash
# List profiles
semantic-index --list-profiles

# Use profile
semantic-index --profile quality

# Override profile setting
semantic-index --profile fast --batch-size 128
```

**Python API:**

```python
from semantic_search.profiles import ProfileManager

pm = ProfileManager()

# Show available profiles
print(pm.list())  # ['fast', 'balanced', 'quality', 'openai', 'multilingual']

# Use profile
settings = pm.apply("quality")

# Create orchestrator with profile
orchestrator = QueryOrchestrator(
    embedding_model=settings["embedding_model"],
    enable_reranking=settings["enable_reranking"],
    ...
)
```

**Estimated Effort:** 1 day
**Owner:** TBD

---

### P3 - Nice to Have Features

#### 15. Multi-Tenancy Support

**Goal:** Support multiple isolated knowledge bases per user/team.

**Use Case:** SaaS deployment serving multiple customers.

**Implementation:**

```python
# Tenant-scoped collections
collection_name = f"tenant_{tenant_id}_{collection_name}"

# Tenant metadata
metadata = {
    "tenant_id": tenant_id,
    "created_by": user_id,
    "access_control": ["user1", "user2"],
}

# Query with tenant isolation
def query(self, query_text, tenant_id):
    # Verify user has access to tenant
    self._verify_access(tenant_id)

    # Route to tenant collection
    collection = self._get_tenant_collection(tenant_id)
    return collection.search(query_text)
```

**Estimated Effort:** 5 days

---

#### 16. GraphRAG Integration

**Goal:** Build knowledge graph from documents, use graph traversal for retrieval.

**Approach:**
1. Extract entities and relationships from chunks
2. Build graph (Neo4j or NetworkX)
3. Combine vector search with graph traversal
4. Return contextually-enriched results

**Example:**

```
Query: "What movies did Leslie act in?"
→ Vector search finds "Leslie Cheung" entity
→ Graph traversal finds all (Leslie Cheung)-[ACTED_IN]->(Movie) relationships
→ Return movies with context from both vector and graph
```

**Estimated Effort:** 7-10 days

---

#### 17. Query Expansion

**Goal:** Expand queries with synonyms, related terms for better recall.

**Techniques:**
- Synonym expansion using WordNet
- LLM-based query rewriting
- Historical query logs

**Example:**

```
Original: "Leslie's films"
Expanded: "Leslie Cheung's movies OR filmography OR cinema OR acting"
```

**Estimated Effort:** 2 days

---

#### 18. Agentic Retrieval

**Goal:** Multi-step retrieval with reasoning.

**Flow:**
1. Classify query complexity
2. Decompose complex queries into sub-questions
3. Retrieve for each sub-question
4. Synthesize final answer

**Example:**

```
Query: "Compare Leslie's early and late career films"
→ Sub-query 1: "Leslie's early career films (1980s)"
→ Sub-query 2: "Leslie's late career films (1990s-2000s)"
→ Synthesize comparison
```

**Estimated Effort:** 5-7 days

---

#### 19. Evaluation Framework

**Goal:** Benchmark retrieval quality and track improvements.

**Metrics:**
- MRR (Mean Reciprocal Rank)
- NDCG (Normalized Discounted Cumulative Gain)
- Precision@K, Recall@K
- Latency (p50, p95, p99)

**Implementation:**

```python
# tests/evaluation/test_retrieval.py

class RetrievalEvaluator:
    def __init__(self, test_cases: List[Dict]):
        """
        test_cases = [
            {
                "query": "Leslie's movies",
                "expected_chunks": [12, 45, 78],  # Relevant chunk indices
                "expected_rank": 1,  # Expected rank of first relevant chunk
            }
        ]
        """
        self.test_cases = test_cases

    def evaluate(self, searcher) -> Dict:
        """Run evaluation and return metrics."""
        mrr_scores = []
        precision_at_5 = []

        for case in self.test_cases:
            results = searcher.search(case["query"], top_k=10)

            # Calculate MRR
            rank = self._find_first_relevant_rank(results, case["expected_chunks"])
            mrr_scores.append(1 / rank if rank else 0)

            # Calculate Precision@5
            top_5 = results[:5]
            relevant = sum(1 for r in top_5 if r["chunk_id"] in case["expected_chunks"])
            precision_at_5.append(relevant / 5)

        return {
            "MRR": np.mean(mrr_scores),
            "Precision@5": np.mean(precision_at_5),
        }
```

**Estimated Effort:** 3 days

---

## Technical Debt

### High Priority Debt 🔴

1. **Bare Exception Handling**
   - **Issue:** `except:` blocks swallow all errors
   - **Fix:** Replace with specific exceptions
   - **Effort:** 4 hours

2. **No Logging**
   - **Issue:** Print statements everywhere
   - **Fix:** Add structured logging
   - **Effort:** 1 day

3. **ChromaDB Tight Coupling**
   - **Issue:** Cannot swap vector databases
   - **Fix:** Repository pattern
   - **Effort:** 3 days

### Medium Priority Debt 🟡

4. **Missing Type Hints in Some Functions**
   - **Issue:** Inconsistent type coverage
   - **Fix:** Add comprehensive type hints
   - **Effort:** 4 hours

5. **Docstring Inconsistencies**
   - **Issue:** Some functions lack docstrings
   - **Fix:** Add missing docstrings
   - **Effort:** 2 hours

6. **Magic Numbers in Code**
   - **Issue:** Some hardcoded values (e.g., batch_size=5000)
   - **Fix:** Move to constants or config
   - **Effort:** 1 hour

### Low Priority Debt 🟢

7. **Utilities Mixed with Core Logic**
   - **Issue:** `scripts/` should be in `src/semantic_search/utils/`
   - **Fix:** Reorganize modules
   - **Effort:** 2 hours

8. **No Dependency Pinning**
   - **Issue:** pyproject.toml has unpinned versions
   - **Fix:** Add lock file (uv lock or poetry.lock)
   - **Effort:** 30 minutes

---

## Performance Optimizations

### Indexing Performance

1. **Parallel File Processing** (2 days)
   - Use `multiprocessing` to process files concurrently
   - Expected: 3-4x speedup for multi-file indexing

2. **GPU Acceleration** (1 day)
   - Document GPU setup for SentenceTransformers
   - Expected: 5-10x speedup on CUDA-enabled systems

3. **Streaming Embeddings** (3 days)
   - Don't load all embeddings into memory
   - Stream directly to ChromaDB
   - Expected: 50% memory reduction

### Search Performance

4. **Query Embedding Caching** (Completed in P1 #7)
   - Cache repeated query embeddings
   - Expected: 100x speedup for cached queries

5. **Result Precomputation** (2 days)
   - Pre-compute popular queries
   - Serve from cache
   - Expected: Sub-millisecond latency for cached queries

6. **Approximate Nearest Neighbors Tuning** (1 day)
   - Tune HNSW parameters (M, ef_construction)
   - Trade accuracy for speed
   - Expected: 2-3x speedup with <1% accuracy loss

### Memory Optimizations

7. **Lazy Loading** (2 days)
   - Load collections on-demand
   - Unload after timeout
   - Expected: 80% memory reduction for idle state

8. **Embedding Quantization** (3 days)
   - Use int8 or float16 instead of float32
   - Expected: 50-75% memory reduction, minimal accuracy loss

---

## Infrastructure & DevOps

### CI/CD Pipeline

```yaml
# .github/workflows/ci.yml

name: CI/CD

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - uses: actions/setup-python@v4
        with:
          python-version: '3.11'

      - name: Install dependencies
        run: |
          pip install uv
          uv pip install -e ".[dev]"

      - name: Run tests
        run: pytest --cov=semantic_search --cov-report=xml

      - name: Upload coverage
        uses: codecov/codecov-action@v3

  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Run pre-commit
        run: pre-commit run --all-files

  build:
    runs-on: ubuntu-latest
    steps:
      - name: Build package
        run: python -m build

      - name: Publish to PyPI
        if: github.event_name == 'release'
        run: twine upload dist/*
```

### Deployment Options

1. **Docker Container** (1 day)
   ```dockerfile
   FROM python:3.11-slim
   WORKDIR /app
   COPY . .
   RUN pip install uv && uv pip install .
   CMD ["semantic-api"]
   ```

2. **Kubernetes Deployment** (2 days)
   - Helm chart
   - Auto-scaling based on query load
   - Redis for distributed caching

3. **Serverless (AWS Lambda)** (3 days)
   - Package as Lambda function
   - API Gateway integration
   - DynamoDB for checkpoints

---

## Research & Experimental

### Advanced Retrieval Techniques

1. **Dense Passage Retrieval (DPR)** - Train custom bi-encoder
2. **ColBERT** - Token-level late interaction
3. **SPLADE** - Sparse embeddings with learned expansion
4. **Generative Retrieval** - Use LLM to generate relevant doc IDs

### Evaluation & Benchmarking

1. **BEIR Benchmark** - Evaluate on standard retrieval datasets
2. **Custom Benchmark** - Leslie Cheung-specific test set
3. **A/B Testing Framework** - Compare retrieval strategies

### Future Tech Exploration

1. **Vector Quantization** - Product quantization for compression
2. **Learned Sparse Retrieval** - Combine dense + sparse
3. **Multi-Vector Representations** - ColBERT-style encoding
4. **Cross-Lingual Retrieval** - Multilingual embeddings

---

## Long-Term Vision (6-12 Months)

### Phase 1: Production Hardening (Months 1-2)
- ✅ Complete all P0 items (testing, logging, config)
- ✅ Deploy to production with monitoring
- ✅ Establish SLAs (99.9% uptime, <500ms p95 latency)

### Phase 2: Feature Expansion (Months 3-4)
- ✅ Hybrid search (semantic + BM25)
- ✅ REST API with authentication
- ✅ Web UI dashboard
- ✅ Multi-tenancy support

### Phase 3: Scale & Performance (Months 5-6)
- ✅ Async query processing
- ✅ Distributed caching (Redis)
- ✅ GPU acceleration
- ✅ Support for 10M+ chunks

### Phase 4: Advanced AI (Months 7-12)
- ✅ GraphRAG integration
- ✅ Agentic retrieval with reasoning
- ✅ Query understanding & expansion
- ✅ Multi-modal search (text + images)
- ✅ Fine-tuned retrieval models

---

## Success Metrics

### Quality Metrics
- **MRR (Mean Reciprocal Rank):** >0.7
- **Precision@5:** >0.8
- **User satisfaction:** >4.5/5 stars

### Performance Metrics
- **Search latency (p95):** <500ms
- **Indexing throughput:** >1000 chunks/sec
- **Cache hit rate:** >60%

### Reliability Metrics
- **Uptime:** 99.9%
- **Error rate:** <0.1%
- **Test coverage:** >80%

### Business Metrics
- **Active users:** Track adoption
- **Queries per day:** Track engagement
- **API usage:** Track integrations

---

## Conclusion

This plan prioritizes **production readiness** (P0-P1) before feature expansion (P2-P3). The critical path is:

1. **Week 1:** Testing, logging, error handling (P0)
2. **Week 2-3:** Checkpointing, caching, async (P1)
3. **Week 4-6:** Hybrid search, reranking, API (P2)
4. **Months 2-6:** Advanced features, scale, optimization (P3)

The system is already well-architected with solid foundations. With these improvements, it can transition from a research-quality prototype to a production-grade RAG system serving real users at scale.

---

**Maintainers:** TBD
**Last Review:** 2026-01-04
**Next Review:** TBD
