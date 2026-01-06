"""
Semantic Search Package

A semantic search system with pluggable embedding providers for searching through
documents using natural language queries.
"""

from semantic_search.core.chunker import Chunk, DocumentChunker
from semantic_search.core.indexer import DocumentIndexer
from semantic_search.core.orchestrator import (
    QueryOrchestrator,
    create_query_orchestrator,
)
from semantic_search.core.reranker import Reranker
from semantic_search.core.searcher import SemanticSearcher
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
    "Chunk",
    "DocumentChunker",
    "DocumentIndexer",
    "QueryOrchestrator",
    "create_query_orchestrator",
    "SemanticSearcher",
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
    # Reranker (used internally by QueryOrchestrator)
    "Reranker",
]
