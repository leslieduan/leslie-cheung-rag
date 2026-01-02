# uv venv
# source .venv/bin/activate
# uv pip install -U sentence-transformers
import os

# Pickle is a simple way to persist Python objects to disk. temporarily used here for experimental and demo. Better to use a vector db for production.
import pickle
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

# sentence-transformers library is used for embedding generation, good for local CPU/GPU embedding tasks, like semantic search, RAG, clustering, classification, etc.
# It adds smart features on top of regular transformer models including pooling (turns variable-length text into a fixed-size vector) and normalization.
# There are over 15,000 pre-trained models on Hugging Face that work directly with sentence-transformers.
from sentence_transformers import SentenceTransformer

# NOTICE!!!! SentenceTransformer is only responsible for embedding, query embedding and document embedding. The similarity search is not done by SentenceTransformer.
# The semantic search logic (e.g., cosine similarity calculation, top-k selection) is implemented manually here for demonstration purposes.
# In production, consider using a dedicated vector database for efficient and scalable semantic search.
documents = [
    "How to fix a flat tire on a bicycle",
    "Replacing a car battery safely",
    "Steps to cook perfect scrambled eggs",
    "How to train a neural network with PyTorch",
    "Fixing transmission problems in a vehicle",
]

EMBEDDINGS_FILE = "doc_embeddings.pkl"


@dataclass
class SearchParams:
    """Parameters for semantic search."""

    query: str
    documents: List[str]
    doc_embeddings: np.ndarray
    model: SentenceTransformer
    top_k: int = 3


def save_embeddings(documents: List[str], embeddings: np.ndarray, filepath: str):
    """Save documents and their embeddings to disk."""
    data = {"documents": documents, "embeddings": embeddings}
    with open(filepath, "wb") as f:
        pickle.dump(data, f)
    print(f"Saved {len(documents)} document embeddings to {filepath}")


def load_embeddings(filepath: str) -> Tuple[List[str], np.ndarray]:
    """Load documents and their embeddings from disk."""
    with open(filepath, "rb") as f:
        data = pickle.load(f)
    print(f"Loaded {len(data['documents'])} document embeddings from {filepath}")
    return data["documents"], data["embeddings"]


def embed_documents(documents: List[str], model: SentenceTransformer) -> np.ndarray:
    """Embed documents and return normalized embeddings."""
    print(f"Embedding {len(documents)} documents...")
    embeddings = model.encode(
        documents, convert_to_numpy=True, normalize_embeddings=True
    )
    return embeddings


def semantic_search(params: SearchParams) -> List[Tuple[str, float]]:
    """
    Perform semantic search on documents using cosine similarity.

    Args:
        params: SearchParams object containing query, documents, embeddings, model, and top_k

    Returns:
        List of tuples containing (document, similarity_score)
    """
    # Ensure top_k doesn't exceed number of documents
    top_k = min(params.top_k, len(params.documents))

    query_embedding = params.model.encode(
        params.query, convert_to_numpy=True, normalize_embeddings=True
    )

    # Compute cosine similarity using dot product
    # Since embeddings are normalized, dot product equals cosine similarity
    scores = params.doc_embeddings @ query_embedding

    # Get indices of top k scores in descending order
    top_indices = np.argsort(scores)[::-1][:top_k]

    result = [(params.documents[i], scores[i]) for i in top_indices]
    return result


def main():
    """Main function to demonstrate semantic search."""
    # By default, PyTorch and SentenceTransformers run on GPU if available
    # For GPU on Apple Silicon, it use device='mps'. For nvidia GPU, it uses device='cuda'.
    # To force CPU usage, set device='cpu' when loading the model
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # Load embeddings if they exist, otherwise create and save them
    if os.path.exists(EMBEDDINGS_FILE):
        loaded_docs, doc_embeddings = load_embeddings(EMBEDDINGS_FILE)
        # Verify documents haven't changed
        if loaded_docs != documents:
            print("Documents changed, re-embedding...")
            doc_embeddings = embed_documents(documents, model)
            save_embeddings(documents, doc_embeddings, EMBEDDINGS_FILE)
    else:
        # First run: embed and save
        doc_embeddings = embed_documents(documents, model)
        save_embeddings(documents, doc_embeddings, EMBEDDINGS_FILE)

    # Now search is fast - only the query gets embedded
    results = semantic_search(
        SearchParams(
            query="car repair",
            documents=documents,
            doc_embeddings=doc_embeddings,
            model=model,
            top_k=3,
        )
    )

    print("\nSearch results for 'car repair':")
    for doc, score in results:
        print(f"  [{score:.3f}] {doc}")


if __name__ == "__main__":
    main()
