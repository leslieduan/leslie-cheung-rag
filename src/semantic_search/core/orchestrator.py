"""
Query Orchestrator

The orchestration layer that coordinates all RAG components.
Serves as the business logic layer between presentation (MCP server, CLI, API)
and data access (searchers, indexes).
"""

from typing import Dict, List, Optional, Tuple

from semantic_search.constants import DEFAULT_CHROMA_DB_PATH, DEFAULT_COLLECTION_NAME
from semantic_search.core.reranker import Reranker
from semantic_search.core.searcher import SemanticSearcher
from semantic_search.core.vector_repositories import VectorRepository
from semantic_search.models.embeddings import EmbeddingProvider
from semantic_search.models.rerankings import RerankingProvider


class QueryOrchestrator:
    """
    Orchestrates RAG queries by coordinating retrieval strategies,
    applying business logic, and formatting results.

    This is the main entry point for all search queries, regardless of
    interface (MCP server, CLI, REST API, etc.).
    """

    # TODOS: investigate what should be in orchestrator, currently it only handle queries.

    # TODOS: Low priority! currently, only can query one collection at a time. Future versions could support multi-collection queries with ranking across collections. But this is a very rare use case though.
    # For most cases, it is always better to put different data sources into one single collection and distinguish them with metadata fields.
    def __init__(
        self,
        vector_repository: VectorRepository,
        reranking_provider: RerankingProvider,
        embedding_provider: EmbeddingProvider,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ):
        """
        Initialize the orchestrator.

        Args:
            collection_name: Name of the ChromaDB collection
            chroma_db_path: Directory path where ChromaDB stores data
            reranking_provider: Optional reranking provider using cross-encoders
                              for improved precision. If None, defaults to
                              SentenceTransformerRerankingProvider.

        Note:
            The embedding model is automatically loaded from the collection metadata.
            This ensures the search model always matches the model used during indexing.
            To use a different embedding model, you must re-index the documents.
        """
        self.collection_name = collection_name
        self.vector_repository = vector_repository
        self.reranking_provider = reranking_provider
        self.embedding_provider = embedding_provider

        # Will be initialized in load()
        self.semantic_searcher = None
        self.reranker = None

    def load(self, verbose: bool = True) -> None:
        """
        Load all searchers and models.

        Automatically loads the embedding model from collection metadata,
        ensuring search always uses the same model as indexing.

        Args:
            verbose: Whether to print loading info
        """

        # Initialize searcher and reranker
        self.semantic_searcher = SemanticSearcher(
            collection_name=self.collection_name,
            embedding_provider=self.embedding_provider,
            vector_repository=self.vector_repository,
        )
        self.reranker = Reranker(self.reranking_provider)

        # Load the searcher
        self.semantic_searcher.load(verbose=verbose)

        # Future: Load other searchers
        # self.keyword_searcher.load(verbose=verbose)

    def query(
        self,
        user_query: str,
        top_k: int = 5,
        filters: Optional[Dict] = None,
        strategy: str = "semantic",
        enable_reranking: Optional[bool] = True,
        rerank_multiplier: int = 5,
        verbose: bool = False,
    ) -> Dict:
        """
        Execute a search query using the orchestration layer.

        This is the main entry point for all queries. It coordinates:
        1. Query understanding (future: classification, filter extraction)
        2. Retrieval strategy selection
        3. Search execution
        4. Reranking (if enabled and reranking_provider is available)
        5. Post-processing and formatting

        Args:
            user_query: The search query
            top_k: Number of results to return after reranking
            filters: Optional metadata filters (future use)
            strategy: Retrieval strategy ("semantic", "keyword", "hybrid")
            enable_reranking: Whether to rerank results. If None, defaults to True
                            when reranking_provider is available, False otherwise.
            rerank_multiplier: How many initial results to fetch before reranking.
                             Initial fetch = top_k * rerank_multiplier. Default: 10.
                             Higher values provide more candidates for reranking but
                             increase computation time.
            verbose: Whether to print progress messages to stdout (default: False).
                    Set to False when using with MCP server to avoid interfering
                    with JSON-RPC communication.

        Returns:
            Dictionary with:
                - results: List of (chunk, score) tuples where:
                    * If reranking disabled: scores are cosine similarities [0, 1]
                      (1 = identical, 0 = unrelated)
                    * If reranking enabled: scores are cross-encoder logits (unbounded)
                      (typically -10 to +10, higher = more relevant, negative is normal)
                - query: Original query
                - query_type: Type of query executed
                - top_k: Number of results returned
                - reranking_used: Whether reranking was applied
                - metadata: Additional metadata about the search

            Note on scores:
                Cross-encoder reranking scores are relative rankings, not probabilities.
                Compare scores within the same query results only (higher = better).
                Don't compare scores across different queries.
        """
        # Future: Query understanding
        # query_type = self._classify_query(user_query)
        # extracted_filters = self._extract_filters(user_query)
        # filters = filters or extracted_filters

        # For now, use simple semantic search
        query_type = "semantic"

        # Determine how many initial results to fetch
        initial_top_k = top_k
        if enable_reranking and self.reranker:
            initial_top_k = top_k * rerank_multiplier

        # Execute retrieval based on strategy
        if strategy == "semantic":
            results = self._semantic_search(user_query, initial_top_k, filters)
        # Future: Add other strategies
        # elif strategy == "keyword":
        #     results = self._keyword_search(user_query, initial_top_k, filters)
        # elif strategy == "hybrid":
        #     results = self._hybrid_search(user_query, initial_top_k, filters)
        else:
            # Default to semantic
            results = self._semantic_search(user_query, initial_top_k, filters)

        if verbose:
            print(
                f"Retrieved {len(results)} results using '{strategy}' strategy before reranking."
            )
        # Apply reranking if enabled
        reranking_used = False
        if enable_reranking and self.reranker and results:
            results = self._rerank_results(user_query, results, top_k=top_k)
            reranking_used = True

        if verbose:
            print(
                f"Retrieved {len(results)} results using '{strategy}' strategy after reranking."
            )

        # Return structured response
        return {
            "results": results,
            "query": user_query,
            "query_type": query_type,
            "top_k": len(results),
            "strategy": strategy,
            "reranking_used": reranking_used,
            "filters_applied": filters or {},
            "metadata": self._get_search_metadata(),
        }

    def _rerank_results(
        self, query: str, results: List[Tuple[Dict, float]], top_k: int
    ) -> List[Tuple[Dict, float]]:
        """
        Rerank search results using the reranking provider.

        Args:
            query: The search query
            results: Initial search results as (chunk, score) tuples
            top_k: Number of top results to return after reranking

        Returns:
            Reranked list of (chunk, score) tuples
        """
        if not self.reranker:
            return results[:top_k]

        return self.reranker.rerank_results(query, results, top_k=top_k)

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
        Get metadata about the search index and orchestrator configuration.

        Returns:
            Dictionary with index metadata and configuration
        """
        metadata = {}
        try:
            metadata = self.semantic_searcher.get_metadata()
        except RuntimeError:
            pass

        # Add collection name
        metadata["collection_name"] = self.collection_name

        # Add reranker information if available
        if self.reranker:
            metadata["reranker_model"] = self.reranker.get_model_name()
            metadata["reranking_available"] = True
        else:
            metadata["reranking_available"] = False

        return metadata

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


def create_query_orchestrator(
    db_path: str = DEFAULT_CHROMA_DB_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> QueryOrchestrator:
    """
    Factory function to create QueryOrchestrator with sensible defaults.

    This function provides a simple API for creating a QueryOrchestrator instance.
    It automatically:
    - Creates a vector repository (ChromaDB)
    - Loads the embedding model from collection metadata
    - Creates a reranking provider with default model

    Args:
        collection_name: Name of the ChromaDB collection (default: from constants)
        chroma_db_path: Directory path where ChromaDB stores data (default: from constants)
        reranking_model: Optional cross-encoder model name for reranking
                        (default: MS_MARCO_MINILM_L12_V2)

    Returns:
        Configured QueryOrchestrator instance ready to use

    Raises:
        FileNotFoundError: If ChromaDB directory doesn't exist
        ValueError: If collection doesn't exist or lacks model metadata

    Example:
        >>> # Simple usage - uses defaults
        >>> orchestrator = create_query_orchestrator()
        >>> orchestrator.load()
        >>> results = orchestrator.query("my query", top_k=5)

        >>> # Custom collection
        >>> orchestrator = create_query_orchestrator(
        ...     collection_name="my_docs",
        ...     chroma_db_path=".my_chroma"
        ... )
        >>> orchestrator.load()

        >>> # Custom reranking model
        >>> from semantic_search.models.rerankings import CrossEncoderModels
        >>> orchestrator = create_query_orchestrator(
        ...     reranking_model=CrossEncoderModels.MS_MARCO_MINILM_L6_V2
        ... )
    """
    from semantic_search.core.vector_repositories import create_vector_repository
    from semantic_search.models.embeddings import create_embedding_provider
    from semantic_search.models.rerankings import (
        CrossEncoderModels,
        create_reranking_provider,
    )

    # Create vector repository
    vector_repository = create_vector_repository("chromadb", db_path=db_path)

    # Load embedding model from collection metadata
    collection = vector_repository.get_collection(collection_name)
    indexed_model = collection.metadata.get("model")
    if not indexed_model:
        raise ValueError(
            f"Collection '{collection_name}' does not have embedding model metadata.\n"
            f"This collection may have been created with an older version.\n"
            f"Please re-index to store model metadata."
        )

    embedding_provider = create_embedding_provider(
        "sentencetransformer", model_name=indexed_model
    )

    reranking_provider = create_reranking_provider(
        "sentencetransformer", model_name=CrossEncoderModels.MS_MARCO_MINILM_L12_V2
    )

    # Create and return orchestrator
    return QueryOrchestrator(
        vector_repository=vector_repository,
        embedding_provider=embedding_provider,
        reranking_provider=reranking_provider,
        collection_name=collection_name,
    )
