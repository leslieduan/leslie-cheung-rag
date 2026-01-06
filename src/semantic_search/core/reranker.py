"""
Reranking Processing Module

Handles reranking of search results using cross-encoder models for better precision.

This module provides the Reranker class used internally by QueryOrchestrator.
Users should use QueryOrchestrator with a reranking_provider rather than
using this module directly.

Typical workflow:
    >>> from semantic_search import QueryOrchestrator
    >>> from semantic_search.models.rerankings import create_reranking_provider
    >>>
    >>> # Create orchestrator with optional custom reranking model
    >>> reranker = create_reranking_provider(
    ...     "sentencetransformer",
    ...     model_name="cross-encoder/ms-marco-MiniLM-L-12-v2"
    ... )
    >>> orchestrator = QueryOrchestrator(reranking_provider=reranker)
    >>> orchestrator.load()  # Embedding model auto-loaded from index
    >>>
    >>> # Query with automatic reranking
    >>> response = orchestrator.query("your query", top_k=10)
    >>> # Results are automatically reranked!
    >>>
    >>> # Or use default reranking model (DeBERTa v3)
    >>> orchestrator = QueryOrchestrator()  # Uses default reranking
    >>> orchestrator.load()
    >>> response = orchestrator.query("your query", top_k=10)
"""

from typing import Dict, List, Optional, Tuple

from semantic_search.models.rerankings import RerankingProvider


class Reranker:
    """
    Handles reranking of search results using cross-encoder models.

    Cross-encoders score query-document pairs directly, providing better
    precision than bi-encoder similarity but at higher computational cost.

    This class is used internally by QueryOrchestrator. Users should
    use the orchestrator's query() method with a reranking_provider
    rather than instantiating this class directly.
    """

    def __init__(self, reranking_provider: RerankingProvider):
        """
        Initialize the reranker.

        Args:
            reranking_provider: Provider for cross-encoder reranking
        """
        self.reranking_provider = reranking_provider

    def rerank_results(
        self,
        query: str,
        results: List[Tuple[Dict, float]],
        top_k: Optional[int] = None,
    ) -> List[Tuple[Dict, float]]:
        """
        Rerank search results using cross-encoder.

        Args:
            query: The search query
            results: List of (chunk_dict, similarity_score) tuples from initial search
                    where similarity_score is cosine similarity [-1, 1]
            top_k: Number of top results to return after reranking (None = return all)

        Returns:
            List of (chunk_dict, rerank_score) tuples, sorted by rerank score descending.

            Note: rerank_score is a cross-encoder logit (unbounded, typically -10 to +10):
                - Higher scores = more relevant (can be +5, +8, etc.)
                - Lower scores = less relevant (can be -2, -5, etc.)
                - Negative scores are normal and indicate lower relevance
                - Scores are relative rankings within this query only
                - Don't compare scores across different queries
        """
        if not results:
            return []

        # Extract documents from results
        documents = [chunk["content"] for chunk, _ in results]
        # Get reranked scores
        indexed_scores = self.reranking_provider.rerank(query, documents, top_k=top_k)

        print(f"Reranking: original top score={indexed_scores}")

        # Map back to original chunks with new scores
        reranked_results = [
            (results[idx][0], float(score)) for idx, score in indexed_scores
        ]

        return reranked_results

    def get_model_name(self) -> str:
        """Return the reranking model name."""
        return self.reranking_provider.get_model_name()
