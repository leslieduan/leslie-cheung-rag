"""
Semantic Search Package

A semantic search system built with sentence transformers for searching through
documents using natural language queries.
"""

from .chunker import Chunk, DocumentChunker
from .indexer import DocumentIndexer
from .searcher import SemanticSearcher

__version__ = "0.1.0"
__all__ = ["Chunk", "DocumentChunker", "DocumentIndexer", "SemanticSearcher"]
