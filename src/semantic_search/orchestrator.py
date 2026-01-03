"""
Query Orchestrator

The orchestration layer that coordinates all RAG components.
Serves as the business logic layer between presentation (MCP server, CLI, API)
and data access (searchers, indexes).
"""

from typing import Dict, List, Optional, Tuple

from semantic_search.constants import DEFAULT_CHROMA_DB_PATH, DEFAULT_COLLECTION_NAME

from .embeddings import EmbeddingProvider, SentenceTransformerProvider
from .searcher import SemanticSearcher


class QueryOrchestrator:
    """
    Orchestrates RAG queries by coordinating retrieval strategies,
    applying business logic, and formatting results.

    This is the main entry point for all search queries, regardless of
    interface (MCP server, CLI, REST API, etc.).
    """

    # TODOS: Low priority! currently, only can query one collection at a time. Future versions could support multi-collection queries with ranking across collections. But this is a very rare use case though.
    # For most cases, it is always better to put different data sources into one single collection and distinguish them with metadata fields.
    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        chroma_db_path: str = DEFAULT_CHROMA_DB_PATH,
        embedding_provider: Optional[EmbeddingProvider] = None,
    ):
        """
        Initialize the orchestrator.

        Args:
            collection_name: Name of the ChromaDB collection
            chroma_db_path: Directory path where ChromaDB stores data
            embedding_provider: Embedding provider to use for both indexing
                              and searching. If None, defaults to
                              SentenceTransformerProvider with all-MiniLM-L6-v2.
        """
        self.collection_name = collection_name
        self.chroma_db_path = chroma_db_path

        # Default to SentenceTransformer for backward compatibility
        if embedding_provider is None:
            embedding_provider = SentenceTransformerProvider()

        self.embedding_provider = embedding_provider

        # Initialize retrieval components with dependency injection
        self.semantic_searcher = SemanticSearcher(
            collection_name, chroma_db_path, embedding_provider
        )

        # Future: Add other searchers
        # self.keyword_searcher = KeywordSearcher(...)
        # self.hybrid_searcher = HybridSearcher(...)

    def load(self, verbose: bool = True) -> None:
        """
        Load all searchers and models.

        Args:
            verbose: Whether to print loading info
        """
        self.semantic_searcher.load(verbose=verbose)

        # Future: Load other searchers
        # self.keyword_searcher.load(verbose=verbose)

    def query(
        self,
        user_query: str,
        top_k: int = 5,
        filters: Optional[Dict] = None,
        strategy: str = "semantic",
    ) -> Dict:
        """
        Execute a search query using the orchestration layer.

        This is the main entry point for all queries. It coordinates:
        1. Query understanding (future: classification, filter extraction)
        2. Retrieval strategy selection
        3. Search execution
        4. Post-processing and formatting

        Args:
            user_query: The search query
            top_k: Number of results to return
            filters: Optional metadata filters (future use)
            strategy: Retrieval strategy ("semantic", "keyword", "hybrid")

        Returns:
            Dictionary with:
                - results: List of (chunk, score) tuples
                - query: Original query
                - query_type: Type of query executed
                - top_k: Number of results returned
                - metadata: Additional metadata about the search
        """
        # Future: Query understanding
        # query_type = self._classify_query(user_query)
        # extracted_filters = self._extract_filters(user_query)
        # filters = filters or extracted_filters

        # For now, use simple semantic search
        query_type = "semantic"

        # Execute retrieval based on strategy
        if strategy == "semantic":
            results = self._semantic_search(user_query, top_k, filters)
        # Future: Add other strategies
        # elif strategy == "keyword":
        #     results = self._keyword_search(user_query, top_k, filters)
        # elif strategy == "hybrid":
        #     results = self._hybrid_search(user_query, top_k, filters)
        else:
            # Default to semantic
            results = self._semantic_search(user_query, top_k, filters)

        # Return structured response
        return {
            "results": results,
            "query": user_query,
            "query_type": query_type,
            "top_k": len(results),
            "strategy": strategy,
            "filters_applied": filters or {},
            "metadata": self._get_search_metadata(),
        }

    def _semantic_search(
        self, query: str, top_k: int, filters: Optional[Dict] = None
    ) -> List[Tuple[Dict, float]]:
        """
        Execute semantic vector search.

        Args:
            query: Search query
            top_k: Number of results
            filters: Metadata filters (not yet implemented)

        Returns:
            List of (chunk, score) tuples
        """
        results = self.semantic_searcher.search(query, top_k)

        # Future: Apply metadata filtering
        # if filters:
        #     results = self._apply_filters(results, filters)

        return results

    def _apply_filters(
        self, results: List[Tuple[Dict, float]], filters: Dict
    ) -> List[Tuple[Dict, float]]:
        """
        Apply metadata filters to results (post-filtering).

        Args:
            results: Search results
            filters: Metadata filters to apply

        Returns:
            Filtered results
        """
        # Future implementation
        # For now, just return results as-is
        return results

    def _get_search_metadata(self) -> Dict:
        """
        Get metadata about the search index.

        Returns:
            Dictionary with index metadata
        """
        try:
            return self.semantic_searcher.get_metadata()
        except RuntimeError:
            return {}

    # Future methods for extended functionality

    def _classify_query(self, query: str) -> str:
        """
        Classify the query type.

        Future implementation using LLM or heuristics to determine:
        - "exact_match": Looking for specific ID, code, name
        - "semantic": Conceptual/meaning-based query
        - "hybrid": Mix of both

        Args:
            query: User query

        Returns:
            Query type string
        """
        # Placeholder for future implementation
        return "semantic"

    def _extract_filters(self, query: str) -> Dict:
        """
        Extract metadata filters from natural language query.

        Example: "Python tutorials from 2024" → {"language": "python", "year": "2024"}

        Args:
            query: User query

        Returns:
            Extracted filters
        """
        # Placeholder for future implementation
        return {}

    def _keyword_search(
        self, query: str, top_k: int, filters: Optional[Dict] = None
    ) -> List[Tuple[Dict, float]]:
        """
        Execute keyword-based search (BM25).

        Future implementation for exact matches, IDs, product codes, etc.

        Args:
            query: Search query
            top_k: Number of results
            filters: Metadata filters

        Returns:
            List of (chunk, score) tuples
        """
        # Placeholder for future KeywordSearcher
        raise NotImplementedError("Keyword search not yet implemented")

    def _hybrid_search(
        self, query: str, top_k: int, filters: Optional[Dict] = None
    ) -> List[Tuple[Dict, float]]:
        """
        Execute hybrid search (semantic + keyword).

        Combines vector similarity and keyword matching for best results.

        Args:
            query: Search query
            top_k: Number of results
            filters: Metadata filters

        Returns:
            List of (chunk, score) tuples
        """
        # Placeholder for future HybridSearcher
        raise NotImplementedError("Hybrid search not yet implemented")

    def format_results(
        self,
        query: str,
        results: List[Tuple[Dict, float]],
        max_content_length: Optional[int] = None,
    ) -> str:
        """
        Format search results as a string.

        Delegates to SemanticSearcher's formatting for now.

        Args:
            query: The search query
            results: List of (chunk, score) tuples
            max_content_length: Maximum content length to display (None = full)

        Returns:
            Formatted results string
        """
        return self.semantic_searcher.format_results(query, results, max_content_length)
