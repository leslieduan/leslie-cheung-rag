"""BM25 keyword search index for hybrid retrieval."""

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

from rank_bm25 import BM25Okapi


class BM25Index:
    """
    BM25 keyword search index using Okapi BM25 algorithm.

    This provides traditional keyword-based search to complement
    semantic vector search in a hybrid retrieval system.
    """

    def __init__(self):
        """Initialize empty BM25 index."""
        self.index = None
        self.documents = []
        self.metadata = []

    def build(self, documents: List[str], metadata: List[Dict[str, Any]]):
        """
        Build BM25 index from documents.

        Args:
            documents: List of document texts
            metadata: List of metadata dicts corresponding to each document
        """
        # Tokenize documents (simple whitespace + lowercase)
        tokenized_docs = [doc.lower().split() for doc in documents]

        # Build BM25 index
        self.index = BM25Okapi(tokenized_docs)
        self.documents = documents
        self.metadata = metadata

    def search(
        self, query: str, top_k: int = 5
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        """
        Search the BM25 index.

        Args:
            query: Search query string
            top_k: Number of top results to return

        Returns:
            List of (document, score, metadata) tuples sorted by score (descending)
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build() first.")

        # Tokenize query
        tokenized_query = query.lower().split()

        # Get BM25 scores for all documents
        scores = self.index.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = scores.argsort()[-top_k:][::-1]

        # Return documents with scores and metadata
        results = [
            (self.documents[idx], float(scores[idx]), self.metadata[idx])
            for idx in top_indices
        ]

        return results

    def save(self, directory: str, collection_name: str):
        """
        Save BM25 index to disk.

        Args:
            directory: Directory to save index
            collection_name: Name of the collection
        """
        if self.index is None:
            raise RuntimeError("No index to save")

        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)

        # Save index object
        index_file = path / f"{collection_name}_bm25.pkl"
        with open(index_file, "wb") as f:
            pickle.dump(self.index, f)

        # Save documents and metadata
        data_file = path / f"{collection_name}_bm25_data.json"
        with open(data_file, "w", encoding="utf-8") as f:
            json.dump(
                {"documents": self.documents, "metadata": self.metadata},
                f,
                ensure_ascii=False,
                indent=2,
            )

    def load(self, directory: str, collection_name: str):
        """
        Load BM25 index from disk.

        Args:
            directory: Directory containing the index
            collection_name: Name of the collection
        """
        path = Path(directory)

        # Load index object
        index_file = path / f"{collection_name}_bm25.pkl"
        if not index_file.exists():
            raise FileNotFoundError(
                f"BM25 index not found: {index_file}. "
                "Run indexing with BM25 support first."
            )

        with open(index_file, "rb") as f:
            self.index = pickle.load(f)

        # Load documents and metadata
        data_file = path / f"{collection_name}_bm25_data.json"
        with open(data_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.documents = data["documents"]
            self.metadata = data["metadata"]

    def get_num_documents(self) -> int:
        """Get the number of documents in the index."""
        return len(self.documents) if self.documents else 0
