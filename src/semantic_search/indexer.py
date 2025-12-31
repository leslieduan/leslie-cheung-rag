"""
Document Indexer

Handles Wikipedia document indexing: reading, chunking, embedding, and persisting.
"""

import os
import pickle
from datetime import datetime
from typing import Dict, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from .chunker import DocumentChunker


class DocumentIndexer:
    """Indexes Wikipedia documents by semantic chunking and embedding."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        target_words: int = 400,
        max_words: int = 600,
        min_words: int = 50,
        batch_size: int = 32,
    ):
        """
        Initialize the indexer.

        Args:
            model_name: SentenceTransformer model to use for embeddings
            target_words: Target words per chunk
            max_words: Maximum words before forcing a split
            min_words: Minimum words for a valid chunk
            batch_size: Batch size for embedding generation
        """
        self.model_name = model_name
        self.target_words = target_words
        self.max_words = max_words
        self.min_words = min_words
        self.batch_size = batch_size
        self.model: Optional[SentenceTransformer] = None
        self.chunker = DocumentChunker(
            target_words=target_words,
            max_words=max_words,
            min_words=min_words,
        )

    def load_model(self):
        """Load the sentence transformer model."""
        if self.model is None:
            self.model = SentenceTransformer(self.model_name)

    def index_document(
        self, filepath: str, output_file: str, verbose: bool = True
    ) -> Dict:
        """
        Index a Wikipedia document: read, chunk semantically, embed, and save.

        Args:
            filepath: Path to Wikipedia cleaned text file to index
            output_file: Where to save the index
            verbose: Whether to print progress

        Returns:
            Dictionary with indexing statistics
        """
        if verbose:
            print(f"\n📚 Indexing document: {filepath}")
            print("=" * 60)

        # Read document
        if verbose:
            print("\n1. Reading document...")

        with open(filepath, "r", encoding="utf-8") as f:
            text = f.read()

        word_count = len(text.split())
        if verbose:
            print(f"   ✓ Loaded {word_count:,} words")

        # Chunk document using hybrid chunking
        if verbose:
            print("\n2. Chunking document (structure-based strategy)...")

        source_filename = os.path.basename(filepath)
        chunks = self.chunker.chunk_text(text, source_file=source_filename)

        if verbose:
            print(f"   ✓ Created {len(chunks)} chunks")
            avg_words = np.mean([c.metadata["word_count"] for c in chunks])
            print(f"   ✓ Average chunk size: {avg_words:.0f} words")

            # Show section distribution
            sections = {}
            for chunk in chunks:
                section = chunk.metadata.get(
                    "chapter", "Unknown"
                )  # 'chapter' key used for sections
                sections[section] = sections.get(section, 0) + 1

            print(f"\n   📖 Wikipedia sections found: {len(sections)}")
            for section, count in list(sections.items())[:5]:
                print(f"      - {section}: {count} chunks")
            if len(sections) > 5:
                print(f"      ... and {len(sections) - 5} more")

        # Load model
        if verbose:
            print(f"\n3. Loading model: {self.model_name}...")
        self.load_model()
        if verbose:
            print("   ✓ Model loaded")

        # Generate embeddings
        if verbose:
            print(f"\n4. Generating embeddings (batch_size={self.batch_size})...")

        chunk_texts = [chunk.content for chunk in chunks]
        embeddings = self.model.encode(
            chunk_texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=verbose,
        )

        if verbose:
            print(f"   ✓ Generated {len(embeddings)} embeddings")
            print(f"   ✓ Embedding shape: {embeddings.shape}")

        # Package data
        if verbose:
            print("\n5. Packaging index...")

        index_data = {
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "content": chunk.content,
                    "metadata": chunk.metadata,
                    "embedding": embeddings[i],
                }
                for i, chunk in enumerate(chunks)
            ],
            "index_metadata": {
                "source_files": [source_filename],
                "num_chunks": len(chunks),
                "model": self.model_name,
                "created_at": datetime.now().isoformat(),
                "total_words": word_count,
                "embedding_dim": embeddings.shape[1],
            },
        }

        # Save to disk
        if verbose:
            print(f"\n6. Saving index to {output_file}...")

        with open(output_file, "wb") as f:
            pickle.dump(index_data, f)

        file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
        if verbose:
            print(f"   ✓ Saved {file_size_mb:.2f} MB")
            print("\n" + "=" * 60)
            print("✅ Indexing complete!")
            print(f"\n   Document: {source_filename}")
            print(f"   Chunks: {len(chunks)}")
            print(f"   Embeddings: {embeddings.shape}")
            print(f"   Output: {output_file}")
            print("=" * 60)

        return {
            "num_chunks": len(chunks),
            "num_sections": len(sections),
            "total_words": word_count,
            "output_file": output_file,
        }
