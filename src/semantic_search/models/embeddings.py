"""
Embedding Providers: expected to be embedding model implementations, instead of generative LLMs models.

Abstracts embedding model implementations to allow swapping between:
- SentenceTransformers (local)
- OpenAI API
- Cohere API
- Custom models

This enables the orchestrator to control embedding strategy without
tight coupling to specific libraries.
"""

from abc import ABC, abstractmethod
from typing import List

import numpy as np


# SentenceTransformer Model Constants
class SentenceTransformerModels:
    """Common SentenceTransformer models with their characteristics."""

    # Fast, lightweight models (good for development/testing)
    ALL_MINILM_L6_V2 = "sentence-transformers/all-MiniLM-L6-v2"  # 384 dims, fastest
    ALL_MINILM_L12_V2 = "sentence-transformers/all-MiniLM-L12-v2"  # 384 dims, faster

    # Balanced performance models
    ALL_MPNET_BASE_V2 = (
        "sentence-transformers/all-mpnet-base-v2"  # 768 dims, good quality
    )

    # High-quality models (best for production)
    BGE_SMALL_EN_V1_5 = "BAAI/bge-small-en-v1.5"  # 384 dims, SOTA performance
    BGE_BASE_EN_V1_5 = "BAAI/bge-base-en-v1.5"  # 768 dims, better quality
    BGE_LARGE_EN_V1_5 = "BAAI/bge-large-en-v1.5"  # 1024 dims, best quality

    # Multilingual models
    PARAPHRASE_MULTILINGUAL_MPNET_BASE_V2 = (
        "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"  # 768 dims
    )

    @classmethod
    def get_info(cls, model_name: str) -> dict:
        """Get information about a model."""
        model_info = {
            cls.ALL_MINILM_L6_V2: {
                "dims": 384,
                "speed": "fastest",
                "quality": "good",
                "use_case": "development, testing",
            },
            cls.ALL_MINILM_L12_V2: {
                "dims": 384,
                "speed": "fast",
                "quality": "good",
                "use_case": "general purpose",
            },
            cls.ALL_MPNET_BASE_V2: {
                "dims": 768,
                "speed": "medium",
                "quality": "very good",
                "use_case": "general purpose",
            },
            cls.BGE_SMALL_EN_V1_5: {
                "dims": 384,
                "speed": "fast",
                "quality": "excellent",
                "use_case": "production (small)",
            },
            cls.BGE_BASE_EN_V1_5: {
                "dims": 768,
                "speed": "medium",
                "quality": "excellent",
                "use_case": "production (medium)",
            },
            cls.BGE_LARGE_EN_V1_5: {
                "dims": 1024,
                "speed": "slower",
                "quality": "best",
                "use_case": "production (large)",
            },
            cls.PARAPHRASE_MULTILINGUAL_MPNET_BASE_V2: {
                "dims": 768,
                "speed": "medium",
                "quality": "good",
                "use_case": "multilingual",
            },
        }
        return model_info.get(model_name, {"dims": "unknown", "info": "custom model"})


class EmbeddingProvider(ABC):
    """Abstract base class for embedding providers."""

    @abstractmethod
    def embed(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        """
        Embed a list of texts into vectors.

        Args:
            texts: List of text strings to embed
            normalize: Whether to L2-normalize embeddings

        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        pass

    @abstractmethod
    def get_dimension(self) -> int:
        """Return the dimensionality of embeddings."""
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Return the model identifier."""
        pass


# same to SentenceTransformerProvider implements EmbeddingProvider in java, and EmbeddingProvider would be an interface in java.
class SentenceTransformerProvider(EmbeddingProvider):
    """Embedding provider using SentenceTransformers (local models)."""

    def __init__(
        self,
        model_name: str = SentenceTransformerModels.BGE_LARGE_EN_V1_5,
        batch_size: int = 32,
    ):
        """
        Initialize SentenceTransformer provider.

        Args:
            model_name: HuggingFace model identifier
            batch_size: Number of texts to encode per batch (default: 32)

        Popular models:
            - all-MiniLM-L6-v2: 384 dims, fast, good quality
            - all-mpnet-base-v2: 768 dims, better quality, slower
            - bge-large-en-v1.5: 1024 dims, SOTA performance
        """
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        """
        Embed texts using SentenceTransformer with batching.

        Args:
            texts: List of texts to embed
            normalize: Whether to L2-normalize embeddings

        Returns:
            Array of embeddings, shape (len(texts), embedding_dim)
        """
        # SentenceTransformer's encode() already handles batching internally,
        # we just pass our batch_size to control memory usage
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )

    def get_dimension(self) -> int:
        """Get embedding dimension from model."""
        return self.model.get_sentence_embedding_dimension()

    def get_model_name(self) -> str:
        """Return model name."""
        return self.model_name


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Embedding provider using OpenAI API."""

    def __init__(
        self,
        model_name: str = "text-embedding-3-small",
        api_key: str = None,
        batch_size: int = 100,
    ):
        """
        Initialize OpenAI embedding provider.

        Args:
            model_name: OpenAI model name
                - text-embedding-3-small: 1536 dims, $0.02/1M tokens
                - text-embedding-3-large: 3072 dims, $0.13/1M tokens
            api_key: OpenAI API key (or set OPENAI_API_KEY env var)
            batch_size: Number of texts to embed per API call

        Note: Requires 'openai' package: pip install openai
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "OpenAI provider requires 'openai' package. "
                "Install with: pip install openai"
            )

        self.model_name = model_name
        self.batch_size = batch_size
        self.client = OpenAI(api_key=api_key)

        # Get dimension by embedding a test text
        test_embedding = self.client.embeddings.create(input=["test"], model=model_name)
        self._dimension = len(test_embedding.data[0].embedding)

    def embed(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        """Embed texts using OpenAI API."""
        all_embeddings = []

        # Process in batches
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            response = self.client.embeddings.create(input=batch, model=self.model_name)
            batch_embeddings = [data.embedding for data in response.data]
            all_embeddings.extend(batch_embeddings)

        embeddings = np.array(all_embeddings, dtype=np.float32)

        # Normalize if requested
        if normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            embeddings = embeddings / norms

        return embeddings

    def get_dimension(self) -> int:
        """Return embedding dimension."""
        return self._dimension

    def get_model_name(self) -> str:
        """Return model name."""
        return self.model_name


# Factory function for easy provider creation
def create_embedding_provider(
    provider_type: str = "sentencetransformer", **kwargs
) -> EmbeddingProvider:
    """
    Factory function to create embedding providers.

    Args:
        provider_type: Type of provider ("sentencetransformer", "openai", "cohere")
        **kwargs: Provider-specific arguments

    Returns:
        EmbeddingProvider instance

    Examples:
        # Local SentenceTransformer
        provider = create_embedding_provider(
            "sentencetransformer",
            model_name="all-MiniLM-L6-v2"
        )

        # OpenAI
        provider = create_embedding_provider(
            "openai",
            model_name="text-embedding-3-small",
            api_key="sk-..."
        )

        # Cohere
        provider = create_embedding_provider(
            "cohere",
            model_name="embed-english-v3.0",
            api_key="..."
        )
    """
    providers = {
        "sentencetransformer": SentenceTransformerProvider,
        "openai": OpenAIEmbeddingProvider,
    }

    provider_type = provider_type.lower()
    if provider_type not in providers:
        raise ValueError(
            f"Unknown provider type: {provider_type}. "
            f"Available: {list(providers.keys())}"
        )

    return providers[provider_type](**kwargs)
