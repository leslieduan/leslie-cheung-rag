"""
Semantic Search Package

A semantic search system with pluggable embedding providers for searching through
documents using natural language queries.
"""

from .chunker import Chunk, DocumentChunker
from .indexer import DocumentIndexer
from .models.embeddings import (
    EmbeddingProvider,
    OpenAIEmbeddingProvider,
    SentenceTransformerModels,
    SentenceTransformerProvider,
)
from .models.rerankings import (
    CrossEncoderModels,
    RerankingProvider,
    SentenceTransformerRerankingProvider,
)
from .orchestrator import QueryOrchestrator
from .reranking import Reranker
from .searcher import SemanticSearcher

__version__ = "0.1.0"
__all__ = [
    "Chunk",
    "DocumentChunker",
    "DocumentIndexer",
    "QueryOrchestrator",
    "SemanticSearcher",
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
