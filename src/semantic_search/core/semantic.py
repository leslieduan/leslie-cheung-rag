"""
Semantic Search Index

Vector-based semantic search using embeddings.
Merges indexing and searching functionality for vector operations.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from semantic_search.constants import DEFAULT_CHROMA_DB_PATH, DEFAULT_COLLECTION_NAME
from semantic_search.core.vector_repositories import VectorRepository
from semantic_search.models.embeddings import EmbeddingProvider


class SemanticIndex:
    """
    Semantic search index using vector embeddings.

    Provides vector-based search to complement keyword (BM25) search.
    Merges functionality from DocumentIndexer and SemanticSearcher.
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_repository: VectorRepository,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ):
        """
        Initialize semantic index.

        Args:
            embedding_provider: Provider for generating embeddings
            vector_repository: Vector database repository (ChromaDB)
            collection_name: Name of the collection
        """
        self.embedding_provider = embedding_provider
        self.vector_repository = vector_repository
        self.collection_name = collection_name
        self.collection = None  # Loaded on-demand

    def build(
        self,
        documents: List[str],
        metadatas: List[Dict],
        batch_size: int = 100,
    ) -> None:
        """
        Build semantic index from documents.

        Generates embeddings and stores them in the vector repository.

        Args:
            documents: List of document texts (chunk contents)
            metadatas: List of metadata dicts corresponding to each document
            batch_size: Batch size for embedding generation (unused, provider handles it)
        """
        if not documents:
            raise ValueError("No documents provided for building index")

        if len(documents) != len(metadatas):
            raise ValueError(
                f"Document count ({len(documents)}) must match metadata count ({len(metadatas)})"
            )

        # Generate embeddings for all documents
        # The embedding provider handles batching internally
        embeddings = self.embedding_provider.embed(documents, normalize=True)

        # Prepare data for vector repository
        # Generate IDs from metadata (assuming chunk_id exists)
        ids = [meta.get("chunk_id", f"chunk_{i}") for i, meta in enumerate(metadatas)]
        embeddings_list = embeddings.tolist()

        # Add to collection in batches
        # Use large batch size for ChromaDB (database writes, not embedding generation)
        chroma_batch_size = 5000
        for i in range(0, len(documents), chroma_batch_size):
            end_idx = min(i + chroma_batch_size, len(documents))
            self.vector_repository.add_vectors(
                collection=self.collection_name,
                ids=ids[i:end_idx],
                embeddings=embeddings_list[i:end_idx],
                documents=documents[i:end_idx],
                metadatas=metadatas[i:end_idx],
            )

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict] = None,
    ) -> List[Tuple[Dict, float]]:
        """
        Search the semantic index using vector similarity.

        Args:
            query: Search query string
            top_k: Number of results to return
            filters: Optional metadata filters (not implemented yet)

        Returns:
            List of (chunk, score) tuples sorted by score (descending)

        Raises:
            RuntimeError: If collection not loaded
        """
        if self.collection is None:
            raise RuntimeError("SemanticIndex not loaded. Call load() first.")

        # Embed query using provider
        query_embedding = self.embedding_provider.embed([query], normalize=True)[0]

        # Query vector repository
        return self.vector_repository.search(
            collection=self.collection_name,
            query_vector=query_embedding,
            top_k=top_k,
        )

    def load(self, verbose: bool = True) -> None:
        """
        Load collection from vector repository.

        Args:
            verbose: Whether to print loading info

        Raises:
            ValueError: If collection doesn't exist
        """
        try:
            self.collection = self.vector_repository.get_collection(
                name=self.collection_name
            )
        except Exception as e:
            raise ValueError(
                f"Collection '{self.collection_name}' not found in {DEFAULT_CHROMA_DB_PATH}. "
                f"Run indexing first. Error: {e}"
            )

        if verbose:
            indexed_model = self.collection.metadata.get("model", "unknown")
            print(f"📚 Loaded ChromaDB collection: {self.collection_name}")
            print(f"   Chunks: {self.collection.count()}")
            print(f"   Embedding model: {indexed_model}")
            print()

    def get_metadata(self) -> Dict:
        """
        Get metadata about the collection.

        Returns:
            Dictionary with collection metadata

        Raises:
            RuntimeError: If collection not loaded
        """
        if self.collection is None:
            raise RuntimeError("SemanticIndex not loaded. Call load() first.")

        return {
            "source_files": [self.collection.metadata.get("source_file", "unknown")],
            "num_chunks": self.collection.count(),
            "model": self.collection.metadata.get("model", "unknown"),
            "created_at": self.collection.metadata.get("created_at", "unknown"),
            "total_words": int(self.collection.metadata.get("total_words", 0)),
            "embedding_dim": int(
                self.collection.metadata.get(
                    "embedding_dim", self.embedding_provider.get_dimension()
                )
            ),
        }
