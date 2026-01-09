"""
Orchestrator

The orchestration layer that coordinates all RAG operations including indexing and querying.
Serves as the single entry point for document indexing, semantic/keyword/hybrid search,
and result reranking. Acts as the business logic layer between presentation layers
(MCP server, CLI, REST API) and data access layers (SemanticIndex, BM25Index).

Architecture:
    - Orchestrator: Coordinates all operations
    - SemanticIndex: Handles vector-based semantic search
    - BM25Index: Handles keyword-based search
    - Reranker: Applies cross-encoder reranking
    - DocumentChunker: Splits documents into chunks (used during indexing)
"""

from typing import Dict, List, Optional, Tuple

from semantic_search.constants import (
    DEFAULT_CHROMA_DB_PATH,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_MAX_WORDS,
    DEFAULT_MIN_WORDS,
    DEFAULT_OVERLAP_WORDS,
    DEFAULT_TARGET_WORDS,
)
from semantic_search.core.bm25 import BM25Index
from semantic_search.core.chunker import Chunk, DocumentChunker
from semantic_search.core.reranker import Reranker
from semantic_search.core.semantic import SemanticIndex
from semantic_search.core.vector_repositories import VectorRepository
from semantic_search.models.embeddings import EmbeddingProvider
from semantic_search.models.rerankings import RerankingProvider


class Orchestrator:
    """
    Orchestrates all RAG operations including document indexing and querying.

    This is the single entry point for:
    - Document indexing: Read files, chunk documents, generate embeddings, build BM25 index
    - Search operations: Semantic search, keyword search, hybrid search with score fusion
    - Result reranking: Apply cross-encoder reranking for improved precision
    - Result formatting: Format results for presentation

    The Orchestrator delegates specialized operations to:
    - SemanticIndex: Vector-based semantic search using embeddings
    - BM25Index: Keyword-based search using Okapi BM25 algorithm
    - DocumentChunker: Text splitting with configurable word counts and overlap
    - Reranker: Cross-encoder reranking for result refinement

    Usage:
        # For indexing
        orch = create_orchestrator()
        orch.index(files=[...])

        # For querying
        orch = create_orchestrator()
        orch.load()
        results = orch.query("search query", strategy="hybrid")

        # For both
        orch = create_orchestrator()
        orch.index(files=[...])
        orch.load()
        results = orch.query("search query")
    """

    # TODOS: Low priority! currently, only can query one collection at a time. Future versions could support multi-collection queries with ranking across collections. But this is a very rare use case though.
    # For most cases, it is always better to put different data sources into one single collection and distinguish them with metadata fields.
    def __init__(
        self,
        vector_repository: VectorRepository,
        reranking_provider: RerankingProvider,
        embedding_provider: EmbeddingProvider,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        # Indexing parameters
        target_words: int = DEFAULT_TARGET_WORDS,
        max_words: int = DEFAULT_MAX_WORDS,
        min_words: int = DEFAULT_MIN_WORDS,
        overlap_words: int = DEFAULT_OVERLAP_WORDS,
    ):
        """
        Initialize the orchestrator.

        Args:
            vector_repository: Vector database repository
            reranking_provider: Reranking provider using cross-encoders
            embedding_provider: Embedding provider for generating embeddings
            collection_name: Name of the ChromaDB collection
            target_words: Target words per chunk (for indexing)
            max_words: Maximum words before forcing a split (for indexing)
            min_words: Minimum words for a valid chunk (for indexing)
            overlap_words: Words to overlap between chunks (for indexing)

        Note:
            The embedding model is automatically loaded from the collection metadata.
            This ensures the search model always matches the model used during indexing.
            To use a different embedding model, you must re-index the documents.
        """
        self.collection_name = collection_name
        self.vector_repository = vector_repository
        self.reranking_provider = reranking_provider
        self.embedding_provider = embedding_provider

        # Indexing configuration
        self.target_words = target_words
        self.max_words = max_words
        self.min_words = min_words
        self.overlap_words = overlap_words

        # Will be initialized in load()
        self.semantic_index = None  # Renamed from semantic_searcher
        self.reranker = None
        self.bm25_index = None

    def load(self, verbose: bool = True) -> None:
        """
        Load indexes and models for searching.

        Automatically loads the embedding model from collection metadata,
        ensuring search always uses the same model as indexing.

        Args:
            verbose: Whether to print loading info
        """

        # Initialize semantic index and reranker
        self.semantic_index = SemanticIndex(
            collection_name=self.collection_name,
            embedding_provider=self.embedding_provider,
            vector_repository=self.vector_repository,
        )
        self.reranker = Reranker(self.reranking_provider)

        # Load the semantic index
        self.semantic_index.load(verbose=verbose)

        # Load BM25 index for hybrid/keyword search
        try:
            self.bm25_index = BM25Index()
            self.bm25_index.load(DEFAULT_CHROMA_DB_PATH, self.collection_name)
            if verbose:
                print(
                    f"🔍 Loaded BM25 index: {self.bm25_index.get_num_documents()} documents"
                )
        except FileNotFoundError:
            if verbose:
                print("⚠️  BM25 index not found (hybrid search unavailable)")
                print("   Run 'semantic-index' to build BM25 index")
            self.bm25_index = None

    def _chunk_files(
        self, files: List[Dict], verbose: bool = True
    ) -> Tuple[List[Chunk], int, int]:
        """
        Read and chunk files into document chunks.

        Args:
            files: List of file configurations
            verbose: If True, print progress information

        Returns:
            Tuple of (all_chunks, total_chunks, total_words)
        """
        import os

        total_chunks = 0
        total_words = 0
        all_chunks = []

        # Create chunker
        chunker = DocumentChunker(
            target_words=self.target_words,
            max_words=self.max_words,
            min_words=self.min_words,
            overlap_words=self.overlap_words,
        )

        num_files = len(files)

        # Process each file, generate chunks for all files
        for idx, file_info in enumerate(files):
            file_path = file_info["filepath"]
            file_source_type = file_info["source_type"]
            file_source_url = file_info.get("source_url")  # Optional

            if verbose:
                if num_files > 1:
                    print(
                        f"\n[{idx + 1}/{num_files}] {os.path.basename(file_path)}",
                        end="",
                    )
                else:
                    print(f"\nProcessing: {os.path.basename(file_path)}")

            # Read and chunk this file
            source_filename = os.path.basename(file_path)

            source_metadata = {
                "source_type": file_source_type,
                "source_file": source_filename,
            }
            if file_source_url:
                source_metadata["source_url"] = file_source_url

            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()

            word_count = len(text.split())
            chunks = chunker.chunk_text(
                text, source_file=source_filename, metadata=source_metadata
            )

            all_chunks.extend(chunks)
            total_chunks += len(chunks)
            total_words += word_count

            if verbose:
                if num_files > 1:
                    print(f" → {word_count:,} words, {len(chunks)} chunks ✓")
                else:
                    print(f"   Words: {word_count:,}")
                    print(f"   Chunks: {len(chunks)}")

        return all_chunks, total_chunks, total_words

    def index(
        self,
        files: List[Dict],
        append: bool = False,
        verbose: bool = True,
    ) -> Dict:
        """
        Index documents: read, chunk, embed, and save.

        Args:
            files: List of file configurations, each dict must contain:
                   - "filepath": str (required) - path to markdown/text file
                   - "source_type": str (required) - "wikipedia", "pdf", "web", etc.
                   - "source_url": str (optional) - URL or identifier
            append: If True, append to existing collection; If False, overwrite
            verbose: If True, print progress information

        Returns:
            Dictionary with indexing statistics
        """
        from datetime import datetime

        import numpy as np

        if not files:
            raise ValueError("No files provided for indexing")

        # Validate each file entry
        for idx, file_info in enumerate(files):
            if not isinstance(file_info, dict):
                raise ValueError(f"File {idx}: must be a dictionary")
            if "filepath" not in file_info:
                raise ValueError(f"File {idx}: missing required 'filepath' field")
            if "source_type" not in file_info:
                raise ValueError(f"File {idx}: missing required 'source_type' field")

        # Show summary
        num_files = len(files)
        if verbose:
            print(f"\n📚 Indexing {num_files} file{'s' if num_files > 1 else ''}")
            print(f"   Collection: {self.collection_name}")
            print(f"   Mode: {'Append' if append else 'Overwrite'}")
            print("=" * 60)

        # Chunk files
        all_chunks, total_chunks, total_words = self._chunk_files(files, verbose)

        # Handle collection: append vs overwrite
        if append:
            # Append mode: if existing, use existing; else, create new
            try:
                collection = self.vector_repository.get_collection(
                    name=self.collection_name
                )
                existing_count = collection.count()
                if verbose:
                    print(
                        f"   Appending to existing collection ({existing_count} existing chunks)"
                    )
            except:
                # Collection doesn't exist, create new
                collection = self.vector_repository.create_collection(
                    name=self.collection_name,
                    metadata={
                        "model": self.embedding_provider.get_model_name(),
                        "created_at": datetime.now().isoformat(),
                        "embedding_dim": str(self.embedding_provider.get_dimension()),
                        "description": "Multi-source RAG collection",
                    },
                )
                if verbose:
                    print(f"   Created new collection")
        else:
            # Overwrite mode: delete old and create new
            try:
                self.vector_repository.delete_collection(name=self.collection_name)
                if verbose:
                    print(f"   Deleted old collection '{self.collection_name}'")
            except:
                pass  # Collection didn't exist

            collection = self.vector_repository.create_collection(
                name=self.collection_name,
                metadata={
                    "model": self.embedding_provider.get_model_name(),
                    "created_at": datetime.now().isoformat(),
                    "embedding_dim": str(self.embedding_provider.get_dimension()),
                    "description": "Multi-source RAG collection",
                },
            )
            if verbose:
                print(f"   Created new collection '{self.collection_name}'")

        # Build semantic index
        documents = [chunk.content for chunk in all_chunks]
        metadatas = [chunk.metadata for chunk in all_chunks]

        if verbose:
            print(f"   Generating embeddings...")

        # Initialize semantic index and build
        self.semantic_index = SemanticIndex(
            embedding_provider=self.embedding_provider,
            vector_repository=self.vector_repository,
            collection_name=self.collection_name,
        )
        self.semantic_index.build(documents, metadatas)

        if verbose:
            print(f"   ✓ Saved {total_chunks} chunks to ChromaDB")

        # Build and save BM25 index for hybrid search
        if verbose:
            print(f"   Building BM25 index for keyword search...")

        bm25_index = BM25Index()
        bm25_index.build(documents, metadatas)
        bm25_index.save(DEFAULT_CHROMA_DB_PATH, self.collection_name)

        if verbose:
            print(f"   ✓ Saved BM25 index ({bm25_index.get_num_documents()} documents)")

            # Summary
            print("\n" + "=" * 60)
            print("✅ Indexing complete!")
            print(f"   Files: {num_files}")
            print(f"   Total chunks: {total_chunks}")
            print(f"   Total words: {total_words:,}")
            print(f"   Collection: {self.collection_name}")
            print(f"   ChromaDB: {DEFAULT_CHROMA_DB_PATH}")
            print(
                f"   BM25 Index: {DEFAULT_CHROMA_DB_PATH}/{self.collection_name}_bm25.pkl"
            )
            print("=" * 60)

        return {
            "num_files": num_files,
            "total_chunks": total_chunks,
            "total_words": total_words,
            "collection_name": self.collection_name,
            "chroma_db_path": DEFAULT_CHROMA_DB_PATH,
        }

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
        elif strategy == "keyword":
            results = self._keyword_search(user_query, initial_top_k, filters)
        elif strategy == "hybrid":
            results = self._hybrid_search(user_query, initial_top_k, filters)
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
        if not self.semantic_index:
            raise RuntimeError("Orchestrator not loaded. Call load() first.")

        results = self.semantic_index.search(query, top_k, filters)

        # Future: Apply metadata filtering
        # if filters:
        #     results = self._apply_filters(results, filters)

        return results

    def _keyword_search(
        self, query: str, top_k: int, filters: Optional[Dict] = None
    ) -> List[Tuple[Dict, float]]:
        """
        Execute BM25 keyword search.

        Args:
            query: Search query
            top_k: Number of results
            filters: Metadata filters (not yet implemented)

        Returns:
            List of (chunk, score) tuples
        """
        if not self.bm25_index:
            raise RuntimeError(
                "BM25 index not loaded. Run 'semantic-index' to build the index."
            )

        # BM25 returns (document, score, metadata) tuples
        bm25_results = self.bm25_index.search(query, top_k)

        # Convert to (chunk_dict, score) format matching semantic search
        results = []
        for doc, score, metadata in bm25_results:
            chunk = {"content": doc, "metadata": metadata}
            results.append((chunk, score))

        return results

    def _hybrid_search(
        self,
        query: str,
        top_k: int,
        filters: Optional[Dict] = None,
        alpha: float = 0.5,
    ) -> List[Tuple[Dict, float]]:
        """
        Execute hybrid search combining semantic and keyword search.

        Uses score fusion: final_score = alpha * semantic_score + (1-alpha) * bm25_score

        Args:
            query: Search query
            top_k: Number of results
            filters: Metadata filters (not yet implemented)
            alpha: Weight for semantic search (0-1). Default 0.5 (equal weight).
                  Higher values favor semantic search.

        Returns:
            List of (chunk, score) tuples sorted by fused score
        """
        if not self.bm25_index:
            # Fallback to semantic search if BM25 not available
            return self._semantic_search(query, top_k, filters)

        # Get more results than needed for better fusion
        fetch_k = top_k * 3

        # Get semantic results
        semantic_results = self._semantic_search(query, fetch_k, filters)

        # Get BM25 results
        keyword_results = self._keyword_search(query, fetch_k, filters)

        # Normalize scores to [0, 1] range
        def normalize_scores(results):
            if not results:
                return {}
            scores = [score for _, score in results]
            min_score = min(scores)
            max_score = max(scores)
            score_range = max_score - min_score
            if score_range == 0:
                return {chunk["content"]: 1.0 for chunk, _ in results}  # All same score
            return {
                chunk["content"]: (score - min_score) / score_range
                for chunk, score in results
            }

        semantic_scores = normalize_scores(semantic_results)
        keyword_scores = normalize_scores(keyword_results)

        # Combine results using score fusion
        all_chunks = {}
        for chunk, _ in semantic_results + keyword_results:
            content = chunk["content"]
            if content not in all_chunks:
                all_chunks[content] = chunk

        # Calculate fused scores
        fused_results = []
        for content, chunk in all_chunks.items():
            sem_score = semantic_scores.get(content, 0.0)
            kw_score = keyword_scores.get(content, 0.0)
            fused_score = alpha * sem_score + (1 - alpha) * kw_score
            fused_results.append((chunk, fused_score))

        # Sort by fused score and return top_k
        fused_results.sort(key=lambda x: x[1], reverse=True)
        return fused_results[:top_k]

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
            metadata = self.semantic_index.get_metadata()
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

    def format_results(
        self,
        query: str,
        results: List[Tuple[Dict, float]],
        max_content_length: Optional[int] = None,
    ) -> str:
        """
        Format search results as a string.

        Args:
            query: The search query
            results: List of (chunk, score) tuples
            max_content_length: Maximum content length to display (None = full)

        Returns:
            Formatted results string
        """
        output = []
        output.append(f"🔍 Query: '{query}'")
        output.append("=" * 80)
        output.append("")

        for i, (chunk, score) in enumerate(results, 1):
            metadata = chunk["metadata"]
            content = chunk["content"]

            # Optionally truncate content
            if max_content_length and len(content) > max_content_length:
                display_content = content[: max_content_length - 3] + "..."
            else:
                display_content = content

            output.append(
                f"{i}. [Score: {score:.3f}] [Chunk ID: {metadata['chunk_index']}] {metadata.get('chapter', 'Unknown')}"
            )
            output.append(
                f"   Words: {metadata['word_count']} | Source: {metadata['source_file']}"
            )
            output.append("")
            output.append(f"   {display_content}")
            output.append("")
            output.append("-" * 80)
            output.append("")

        return "\n".join(output)


def create_orchestrator(
    db_path: str = DEFAULT_CHROMA_DB_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    target_words: int = DEFAULT_TARGET_WORDS,
    max_words: int = DEFAULT_MAX_WORDS,
    min_words: int = DEFAULT_MIN_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
    batch_size: int = 32,
) -> Orchestrator:
    """
    Factory function to create Orchestrator with sensible defaults.

    This function provides a unified API for creating an Orchestrator instance
    that can handle both indexing and querying operations.

    It automatically:
    - Creates a vector repository (ChromaDB)
    - Loads the embedding model from collection metadata (if collection exists)
    - Falls back to default model if collection doesn't exist (for indexing)
    - Creates a reranking provider with default model

    Args:
        db_path: Directory path where ChromaDB stores data (default: from constants)
        collection_name: Name of the ChromaDB collection (default: from constants)
        target_words: Target words per chunk (for indexing, default: from constants)
        max_words: Maximum words before forcing a split (for indexing, default: from constants)
        min_words: Minimum words for a valid chunk (for indexing, default: from constants)
        overlap_words: Words to overlap between chunks (for indexing, default: from constants)
        batch_size: Batch size for embedding generation (for indexing, default: 32)

    Returns:
        Configured Orchestrator instance ready for both indexing and querying

    Example:
        >>> # For indexing
        >>> orchestrator = create_orchestrator()
        >>> orchestrator.index(files=[...])

        >>> # For querying
        >>> orchestrator = create_orchestrator()
        >>> orchestrator.load()
        >>> results = orchestrator.query("my query", top_k=5)

        >>> # For both (index then query)
        >>> orchestrator = create_orchestrator()
        >>> orchestrator.index(files=[...])
        >>> orchestrator.load()
        >>> results = orchestrator.query("my query")
    """
    from semantic_search.core.vector_repositories import create_vector_repository
    from semantic_search.models.embeddings import (
        SentenceTransformerModels,
        create_embedding_provider,
    )
    from semantic_search.models.rerankings import (
        CrossEncoderModels,
        create_reranking_provider,
    )

    # Create vector repository
    vector_repository = create_vector_repository("chromadb", db_path=db_path)

    # Try to load embedding model from collection metadata
    # If collection doesn't exist (indexing case), use default model
    try:
        collection = vector_repository.get_collection(collection_name)
        indexed_model = collection.metadata.get("model")
        if indexed_model:
            embedding_provider = create_embedding_provider(
                "sentencetransformer", model_name=indexed_model, batch_size=batch_size
            )
        else:
            # Fallback to default
            embedding_provider = create_embedding_provider(
                "sentencetransformer",
                model_name=SentenceTransformerModels.BGE_LARGE_EN_V1_5,
                batch_size=batch_size,
            )
    except:
        # Collection doesn't exist (indexing case) - use default model
        embedding_provider = create_embedding_provider(
            "sentencetransformer",
            model_name=SentenceTransformerModels.BGE_LARGE_EN_V1_5,
            batch_size=batch_size,
        )

    reranking_provider = create_reranking_provider(
        "sentencetransformer", model_name=CrossEncoderModels.MS_MARCO_MINILM_L12_V2
    )

    # Create and return orchestrator
    return Orchestrator(
        vector_repository=vector_repository,
        embedding_provider=embedding_provider,
        reranking_provider=reranking_provider,
        collection_name=collection_name,
        target_words=target_words,
        max_words=max_words,
        min_words=min_words,
        overlap_words=overlap_words,
    )
