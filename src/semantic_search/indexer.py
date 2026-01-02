"""
Document Indexer

Handles Wikipedia document indexing: reading, chunking, embedding, and persisting to ChromaDB.
"""

import os
from datetime import datetime
from typing import Dict, Optional

import chromadb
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
        self,
        filepath: str,
        collection_name: str = "wikipedia",
        chroma_db_path: str = ".chroma",
        verbose: bool = True,
    ) -> Dict:
        """
        Index a Wikipedia document: read, chunk semantically, embed, and save to ChromaDB.

        Args:
            filepath: Path to Wikipedia cleaned text file to index
            collection_name: Name of the ChromaDB collection (default: "wikipedia")
            chroma_db_path: Directory path where ChromaDB stores data (default: ".chroma")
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

        # Initialize ChromaDB client
        if verbose:
            print(f"\n5. Initializing ChromaDB at {chroma_db_path}...")

        client = chromadb.PersistentClient(path=chroma_db_path)

        # Delete collection if it exists (to allow re-indexing)
        try:
            client.delete_collection(name=collection_name)
            if verbose:
                print(f"   ✓ Deleted existing collection '{collection_name}'")
        except:
            pass  # Collection doesn't exist yet

        # Clean up orphaned segments (ChromaDB v1.4.0 manual GC workaround)
        #
        # ChromaDB's delete_collection() removes metadata from SQLite but leaves
        # UUID segment folders on disk. As of v1.4.0, there's no automatic GC.
        #
        # This manual cleanup:
        # 1. Queries SQLite to find segments still referenced by collections
        # 2. Removes UUID folders that aren't in the segments table
        # 3. Safe for multi-collection scenarios
        try:
            import re
            import shutil
            import sqlite3

            # Get active segment IDs from SQLite
            db_path = os.path.join(chroma_db_path, "chroma.sqlite3")
            if os.path.exists(db_path):
                conn = sqlite3.connect(db_path)
                cursor = conn.cursor()
                cursor.execute("SELECT id FROM segments WHERE scope = 'VECTOR'")
                active_segment_ids = {row[0] for row in cursor.fetchall()}
                conn.close()

                # Find and remove orphaned UUID folders
                uuid_pattern = re.compile(
                    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
                )

                for item in os.listdir(chroma_db_path):
                    item_path = os.path.join(chroma_db_path, item)
                    if os.path.isdir(item_path) and uuid_pattern.match(item):
                        # Remove if not in active segments
                        if item not in active_segment_ids:
                            shutil.rmtree(item_path)
                            if verbose:
                                print(
                                    f"   ✓ Cleaned up orphaned segment: {item[:8]}..."
                                )
        except Exception as e:
            # Don't fail indexing if cleanup fails
            if verbose:
                print(f"   ⚠ Warning: Could not clean up orphaned segments: {e}")
            pass

        # Create collection with metadata
        collection = client.create_collection(
            name=collection_name,
            metadata={
                "source_file": source_filename,
                "model": self.model_name,
                "created_at": datetime.now().isoformat(),
                "total_words": str(word_count),
                "embedding_dim": str(embeddings.shape[1]),
                "num_chunks": str(len(chunks)),
            },
        )

        if verbose:
            print(f"   ✓ Created collection '{collection_name}'")

        # Save to ChromaDB
        if verbose:
            print(f"\n6. Saving {len(chunks)} chunks to ChromaDB...")

        # Prepare data for ChromaDB
        ids = [chunk.chunk_id for chunk in chunks]
        documents = [chunk.content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        embeddings_list = embeddings.tolist()

        # Add to collection in batches (ChromaDB recommends < 40k documents per batch)
        batch_size = 1000
        for i in range(0, len(chunks), batch_size):
            end_idx = min(i + batch_size, len(chunks))
            collection.add(
                ids=ids[i:end_idx],
                embeddings=embeddings_list[i:end_idx],
                documents=documents[i:end_idx],
                metadatas=metadatas[i:end_idx],
            )
            if verbose and len(chunks) > batch_size:
                print(
                    f"   ✓ Saved batch {i // batch_size + 1} ({end_idx}/{len(chunks)})"
                )

        if verbose:
            print(f"   ✓ All chunks saved to ChromaDB")
            print("\n" + "=" * 60)
            print("✅ Indexing complete!")
            print(f"\n   Document: {source_filename}")
            print(f"   Chunks: {len(chunks)}")
            print(f"   Embeddings: {embeddings.shape}")
            print(f"   ChromaDB: {chroma_db_path}")
            print(f"   Collection: {collection_name}")
            print("=" * 60)

        return {
            "num_chunks": len(chunks),
            "num_sections": len(sections),
            "total_words": word_count,
            "collection_name": collection_name,
            "chroma_db_path": chroma_db_path,
        }
