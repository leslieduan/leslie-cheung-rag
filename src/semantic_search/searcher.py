"""
Semantic Searcher

Handles semantic search over indexed document chunks.
"""

import os
import pickle
from typing import Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer


class SemanticSearcher:
    """Performs semantic search on indexed documents."""

    def __init__(
        self,
        index_file: str,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        """
        Initialize the searcher.

        Args:
            index_file: Path to the index file
            model_name: SentenceTransformer model to use
        """
        self.index_file = index_file
        self.model_name = model_name
        self.index_data = None
        self.model = None

    def load(self, verbose: bool = True) -> None:
        """
        Load the index and model.

        Args:
            verbose: Whether to print loading info
        """
        # Load index
        if not os.path.exists(self.index_file):
            raise FileNotFoundError(
                f"Index file '{self.index_file}' not found. Run indexing first."
            )

        with open(self.index_file, "rb") as f:
            self.index_data = pickle.load(f)

        if verbose:
            metadata = self.index_data["index_metadata"]
            print(f"📚 Loaded index: {metadata['source_files'][0]}")
            print(f"   Chunks: {metadata['num_chunks']}")
            print(f"   Model: {metadata['model']}")
            print()

        # Load model
        self.model = SentenceTransformer(self.model_name)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[Dict, float]]:
        """
        Search for relevant chunks using semantic similarity.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of (chunk, score) tuples
        """
        if self.index_data is None or self.model is None:
            raise RuntimeError("Searcher not loaded. Call load() first.")

        # Embed query
        query_embedding = self.model.encode(
            query, convert_to_numpy=True, normalize_embeddings=True
        )

        # Get all chunk embeddings
        chunk_embeddings = np.array(
            [chunk["embedding"] for chunk in self.index_data["chunks"]]
        )

        # Compute similarity scores
        scores = chunk_embeddings @ query_embedding

        # Get top-k indices
        top_k = min(top_k, len(scores))
        top_indices = np.argsort(scores)[::-1][:top_k]

        # Return chunks with scores
        results = [
            (self.index_data["chunks"][i], float(scores[i])) for i in top_indices
        ]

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
