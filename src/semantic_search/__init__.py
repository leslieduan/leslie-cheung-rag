"""
Semantic Search Package

A semantic search system with pluggable embedding providers for searching through
documents using natural language queries.
"""

from .chunker import Chunk, DocumentChunker
from .embeddings import (
    EmbeddingProvider,
    OpenAIEmbeddingProvider,
    SentenceTransformerModels,
    SentenceTransformerProvider,
)
from .indexer import DocumentIndexer
from .orchestrator import QueryOrchestrator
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
]
