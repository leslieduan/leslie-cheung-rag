"""
Semantic Search Package

A semantic search system with pluggable embedding providers for searching through
documents using natural language queries.
"""

from semantic_search.core.bm25 import BM25Index
from semantic_search.core.chunker import Chunk, DocumentChunker
from semantic_search.core.orchestrator import Orchestrator, create_orchestrator
from semantic_search.core.reranker import Reranker
from semantic_search.core.semantic import SemanticIndex
from semantic_search.core.vector_repositories import (
    ChromaDBRepository,
    VectorRepository,
    create_vector_repository,
)
from semantic_search.models.embeddings import (
    EmbeddingProvider,
    OpenAIEmbeddingProvider,
    SentenceTransformerModels,
    SentenceTransformerProvider,
)
from semantic_search.models.rerankings import (
    CrossEncoderModels,
    RerankingProvider,
    SentenceTransformerRerankingProvider,
)

__version__ = "0.1.0"
__all__ = [
    # Core classes
    "Orchestrator",
    "create_orchestrator",
    "SemanticIndex",
    "BM25Index",
    "Chunk",
    "DocumentChunker",
    "Reranker",
    # Vector repositories
    "VectorRepository",
    "ChromaDBRepository",
    "create_vector_repository",
    # Embedding providers
    "EmbeddingProvider",
    "SentenceTransformerProvider",
    "SentenceTransformerModels",
    "OpenAIEmbeddingProvider",
    # Reranking providers
    "RerankingProvider",
    "SentenceTransformerRerankingProvider",
    "CrossEncoderModels",
]
