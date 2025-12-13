# uv venv
# source .venv/bin/activate
# uv pip install -U sentence-transformers
from typing import List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

documents = [
    "How to fix a flat tire on a bicycle",
    "Replacing a car battery safely",
    "Steps to cook perfect scrambled eggs",
    "How to train a neural network with PyTorch",
    "Fixing transmission problems in a vehicle",
]


def semantic_search(
    query: str,
    documents: List[str],
    doc_embeddings: np.ndarray,
    model: SentenceTransformer,
    top_k: int = 3,
) -> List[Tuple[str, float]]:
    """
    Perform semantic search on documents using cosine similarity.

    Args:
        query: Search query string
        documents: List of document strings to search
        doc_embeddings: Pre-computed normalized embeddings for documents
        model: SentenceTransformer model for encoding the query
        top_k: Number of top results to return

    Returns:
        List of tuples containing (document, similarity_score)
    """
    # Ensure top_k doesn't exceed number of documents
    top_k = min(top_k, len(documents))

    query_embedding = model.encode(
        query, convert_to_numpy=True, normalize_embeddings=True
    )

    # Compute cosine similarity using dot product
    # Since embeddings are normalized, dot product equals cosine similarity
    scores = doc_embeddings @ query_embedding

    # Get indices of top k scores in descending order
    top_indices = np.argsort(scores)[::-1][:top_k]

    result = [(documents[i], scores[i]) for i in top_indices]
    return result


def main():
    """Main function to demonstrate semantic search."""
    # By default, PyTorch and SentenceTransformers run on CPU
    # For GPU on Apple Silicon, use device='mps'
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    doc_embeddings = model.encode(
        documents, convert_to_numpy=True, normalize_embeddings=True
    )

    results = semantic_search("car repair", documents, doc_embeddings, model, 3)

    print("Search results for 'car repair':")
    for doc, score in results:
        print(f"  [{score:.3f}] {doc}")


if __name__ == "__main__":
    main()
