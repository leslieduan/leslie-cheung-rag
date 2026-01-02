"""
Semantic Searcher

Handles semantic search over indexed document chunks stored in ChromaDB.
"""

import os
from typing import Dict, List, Tuple

import chromadb
from sentence_transformers import SentenceTransformer


class SemanticSearcher:
    """Performs semantic search on indexed documents stored in ChromaDB."""

    def __init__(
        self,
        collection_name: str = "wikipedia",
        chroma_db_path: str = ".chroma",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        """
        Initialize the searcher.

        Args:
            collection_name: Name of the ChromaDB collection (default: "wikipedia")
            chroma_db_path: Directory path where ChromaDB stores data (default: ".chroma")
            model_name: SentenceTransformer model to use
        """
        self.collection_name = collection_name
        self.chroma_db_path = chroma_db_path
        self.model_name = model_name
        self.collection = None
        self.client = None
        self.model = None

    def load(self, verbose: bool = True) -> None:
        """
        Load the ChromaDB collection and model.

        Args:
            verbose: Whether to print loading info
        """
        # Check if ChromaDB directory exists
        if not os.path.exists(self.chroma_db_path):
            raise FileNotFoundError(
                f"ChromaDB directory '{self.chroma_db_path}' not found. Run indexing first."
            )

        # Load ChromaDB client and collection
        self.client = chromadb.PersistentClient(path=self.chroma_db_path)

        try:
            self.collection = self.client.get_collection(name=self.collection_name)
        except Exception as e:
            raise ValueError(
                f"Collection '{self.collection_name}' not found in {self.chroma_db_path}. "
                f"Run indexing first. Error: {e}"
            )

        if verbose:
            print(f"📚 Loaded ChromaDB collection: {self.collection_name}")
            print(f"   Chunks: {self.collection.count()}")
            print(f"   Model: {self.collection.metadata.get('model', self.model_name)}")
            print()

        # Load sentence transformer model
        self.model = SentenceTransformer(self.model_name)

    def get_metadata(self) -> Dict:
        """
        Get metadata about the collection.

        Returns:
            Dictionary with collection metadata
        """
        if self.collection is None:
            raise RuntimeError("Searcher not loaded. Call load() first.")

        return {
            "source_files": [self.collection.metadata.get("source_file", "unknown")],
            "num_chunks": self.collection.count(),
            "model": self.collection.metadata.get("model", self.model_name),
            "created_at": self.collection.metadata.get("created_at", "unknown"),
            "total_words": int(self.collection.metadata.get("total_words", 0)),
            "embedding_dim": int(self.collection.metadata.get("embedding_dim", 384)),
        }

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict, float]]:
        """
        Search for relevant chunks using semantic similarity.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of (chunk, score) tuples
        """
        if self.collection is None or self.model is None:
            raise RuntimeError("Searcher not loaded. Call load() first.")

        # Embed query
        query_embedding = self.model.encode(
            query, convert_to_numpy=True, normalize_embeddings=True
        )

        # Query ChromaDB
        chroma_results = self.collection.query(
            query_embeddings=[query_embedding.tolist()], n_results=top_k
        )

        # Convert ChromaDB results to expected format: List[Tuple[Dict, float]]
        # ChromaDB returns: {'ids': [[...]], 'distances': [[...]], 'metadatas': [[...]], 'documents': [[...]]}
        results = []

        # ChromaDB uses cosine distance by default, convert to similarity score
        # cosine_similarity = 1 - cosine_distance
        for i in range(len(chroma_results["ids"][0])):
            chunk = {
                "content": chroma_results["documents"][0][i],
                "metadata": chroma_results["metadatas"][0][i],
            }
            # Convert distance to similarity score
            distance = chroma_results["distances"][0][i]
            similarity_score = 1 - distance

            results.append((chunk, float(similarity_score)))

        return results

    def format_results(
        self,
        query: str,
        results: List[Tuple[Dict, float]],
        max_content_length: int = None,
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
