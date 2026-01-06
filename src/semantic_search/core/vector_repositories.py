"""
Vector Repository Pattern

Abstracts vector database operations to allow swapping between different
vector database implementations (ChromaDB, Pinecone, Weaviate, etc.).
"""

import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class VectorRepository(ABC):
    """
    Abstract base class for vector databases.
    """

    @abstractmethod
    def create_collection(self, name: str, metadata: Dict) -> None:
        """Create a new collection."""
        pass

    @abstractmethod
    def delete_collection(self, name: str) -> None:
        """Delete a collection."""
        pass

    @abstractmethod
    def add_vectors(
        self,
        collection: str,
        vectors: np.ndarray,
        documents: List[str],
        metadatas: List[Dict],
        ids: List[str],
    ) -> None:
        """Add vectors to collection."""
        pass

    @abstractmethod
    def search(
        self,
        collection: str,
        query_vector: np.ndarray,
        top_k: int,
        filters: Optional[Dict] = None,
    ) -> List[Tuple[Dict, float]]:
        """Search for similar vectors."""
        pass

    @abstractmethod
    def get_collection(self, name: str) -> Any:
        """Get collection object (implementation-specific)."""
        pass

    @abstractmethod
    def get_collection_info(self, name: str) -> Dict:
        """Get collection metadata and stats."""
        pass


class ChromaDBRepository(VectorRepository):
    """
    ChromaDB implementation of VectorRepository.

    Provides a concrete implementation of the vector repository interface
    using ChromaDB as the underlying storage backend.

    Args:
        db_path: Directory path where ChromaDB stores data
    """

    def __init__(self, db_path: str):
        import chromadb

        self.db_path = db_path
        if not os.path.exists(self.db_path):
            raise FileNotFoundError(
                f"ChromaDB directory '{self.db_path}' not found. Run indexing first."
            )
        self.client = chromadb.PersistentClient(path=db_path)

    def create_collection(self, name: str, metadata: Dict) -> None:
        """
        Create a new collection with the given name and metadata.

        Args:
            name: Collection name
            metadata: Collection metadata (e.g., model name, embedding dim)

        Raises:
            ValueError: If collection already exists
        """
        self.client.create_collection(name=name, metadata=metadata)

    def delete_collection(self, name: str) -> None:
        """
        Delete a collection by name.

        Args:
            name: Collection name

        Raises:
            ValueError: If collection doesn't exist
        """
        self.client.delete_collection(name=name)

    def add_vectors(
        self,
        collection: str,
        embeddings: np.ndarray,
        documents: List[str],
        metadatas: List[Dict],
        ids: List[str],
    ) -> None:
        """
        Add vectors with documents and metadata to a collection.

        Args:
            collection: Collection name
            embeddings: Vector embeddings as numpy array (shape: [n, embedding_dim])
            documents: Text content corresponding to each vector
            metadatas: Metadata dicts for each document
            ids: Unique IDs for each document

        Raises:
            ValueError: If collection doesn't exist or dimensions don't match
        """
        coll = self.client.get_collection(name=collection)
        coll.add(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids,
        )

    def search(
        self,
        collection: str,
        query_vector: np.ndarray,
        top_k: int,
        filters: Optional[Dict] = None,
    ) -> List[Tuple[Dict, float]]:
        """
        Search for similar vectors in a collection.

        Args:
            collection: Collection name
            query_vector: Query vector as numpy array (shape: [embedding_dim])
            top_k: Number of results to return
            filters: Optional metadata filters (e.g., {"chapter": "Chapter 1"})

        Returns:
            List of (chunk_dict, similarity_score) tuples, sorted by score descending.
            chunk_dict contains "content" and "metadata" keys.
            similarity_score is cosine similarity in range [-1, 1].

        Raises:
            ValueError: If collection doesn't exist
        """
        coll = self.client.get_collection(name=collection)

        # Ensure query_vector is a list (ChromaDB expects list of lists)
        if len(query_vector.shape) == 1:
            query_embeddings = [query_vector.tolist()]
        else:
            query_embeddings = query_vector.tolist()

        results = coll.query(
            query_embeddings=query_embeddings,
            n_results=top_k,
            where=filters,
        )

        hits = []
        for i in range(len(results["ids"][0])):
            chunk = {
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
            }
            # Convert distance to similarity score (ChromaDB uses cosine distance)
            distance = results["distances"][0][i]
            similarity_score = 1 - distance

            hits.append((chunk, float(similarity_score)))

        return hits

    def get_collection(self, name: str) -> Any:
        """
        Get the raw collection object (ChromaDB-specific).

        Args:
            name: Collection name

        Returns:
            ChromaDB Collection object

        Raises:
            ValueError: If collection doesn't exist
        """
        return self.client.get_collection(name=name)

    def get_collection_info(self, name: str) -> Dict:
        """
        Get collection metadata and statistics.

        Args:
            name: Collection name

        Returns:
            Dictionary with collection info (name, metadata, count)

        Raises:
            ValueError: If collection doesn't exist
        """
        coll = self.client.get_collection(name=name)
        return {
            "name": coll.name,
            "metadata": coll.metadata,
            "count": coll.count(),
        }


def create_vector_repository(
    repository_type: str = "chromadb", **kwargs
) -> VectorRepository:
    """
    Factory function to create vector repository instances.

    Args:
        repository_type: Type of repository ("chromadb")
        **kwargs: Repository-specific arguments

    Returns:
        VectorRepository instance

    Raises:
        ValueError: If repository_type is unknown

    Examples:
        # Create ChromaDB repository
        repo = create_vector_repository("chromadb", db_path=".chroma")

        # Use in searcher
        searcher = SemanticSearcher(
            repository=repo,
            collection_name="my_docs",
            embedding_provider=provider
        )
    """
    repositories = {
        "chromadb": ChromaDBRepository,
    }

    repository_type = repository_type.lower()
    if repository_type not in repositories:
        raise ValueError(
            f"Unknown repository_type: {repository_type}. "
            f"Available: {list(repositories.keys())}"
        )

    return repositories[repository_type](**kwargs)
