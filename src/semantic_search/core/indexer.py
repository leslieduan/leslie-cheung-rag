"""
Document Indexer

Handles Wikipedia document indexing: reading, chunking, embedding, and persisting to ChromaDB.
"""

import os
from datetime import datetime
from typing import Dict

import numpy as np

from semantic_search.constants import (
    DEFAULT_CHROMA_DB_PATH,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_MAX_WORDS,
    DEFAULT_MIN_WORDS,
    DEFAULT_OVERLAP_WORDS,
    DEFAULT_TARGET_WORDS,
)
from semantic_search.core.chunker import DocumentChunker
from semantic_search.core.vector_repositories import VectorRepository
from semantic_search.models.embeddings import EmbeddingProvider


class DocumentIndexer:
    """Indexes Wikipedia documents by semantic chunking and embedding."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_repository: VectorRepository,
        target_words: int = DEFAULT_TARGET_WORDS,
        max_words: int = DEFAULT_MAX_WORDS,
        min_words: int = DEFAULT_MIN_WORDS,
        overlap_words: int = DEFAULT_OVERLAP_WORDS,
    ):
        """
        Initialize the indexer.

        Args:
            embedding_provider: Provider for generating embeddings (handles batching internally)
            target_words: Target words per chunk
            max_words: Maximum words before forcing a split
            min_words: Minimum words for a valid chunk
            overlap_words: Words to overlap between consecutive chunks
        """
        self.embedding_provider = embedding_provider
        self.vector_repository = vector_repository
        self.target_words = target_words
        self.max_words = max_words
        self.min_words = min_words
        self.overlap_words = overlap_words
        self.chunker = DocumentChunker(
            target_words=target_words,
            max_words=max_words,
            min_words=min_words,
            overlap_words=overlap_words,
        )

    def index_document(
        self,
        files: list[dict],
        collection_name: str = DEFAULT_COLLECTION_NAME,
        append: bool = False,
        verbose: bool = True,
    ) -> Dict:
        """
        Index one or multiple documents: read, chunk, embed, and save to ChromaDB.

        Args:
            files: List of file configurations, each dict must contain:
                   - "filepath": str (required) - path to markdown/text file
                   - "source_type": str (required) - "wikipedia", "pdf", "web", etc.
                   - "source_url": str (optional) - URL or identifier
            collection_name: Name of the ChromaDB collection
            db_path: Directory path where ChromaDB stores data
            append: If True, append files to existing collection;
                   If False, overwrite collection (delete old, create new)
            verbose: If True, print progress information

        Returns:
            Dictionary with indexing statistics

        Example:
            files = [
                {"filepath": "data/wiki.md", "source_type": "wikipedia", "source_url": "https://..."},
                {"filepath": "data/book.md", "source_type": "pdf", "source_url": "Book Title"}
            ]
            indexer.index_document(files, collection_name="knowledge")
        """
        if not files:
            raise ValueError("No files provided for indexing")

        # Validate each file entry
        for idx, file_info in enumerate(files):
            if not isinstance(file_info, dict):
                raise ValueError(f"File {idx}: must be a dictionary")
            if "filepath" not in file_info:
                raise ValueError(f"File {idx}: missing required 'filepath' field")
            if "source_type" not in file_info:
                raise ValueError(f"File {idx}: missing required 'source_type' field")

        total_chunks = 0
        total_words = 0
        all_chunks = []
        all_embeddings = []

        # Show summary
        num_files = len(files)
        if verbose:
            print(f"\n📚 Indexing {num_files} file{'s' if num_files > 1 else ''}")
            print(f"   Collection: {collection_name}")
            print(f"   Mode: {'Append' if append else 'Overwrite'}")
            print("=" * 60)

        # Process each file, generate chunks and embeddings for all files
        for idx, file_info in enumerate(files):
            file_path = file_info["filepath"]
            file_source_type = file_info["source_type"]
            file_source_url = file_info.get("source_url")  # Optional

            if verbose:
                if num_files > 1:
                    print(
                        f"\n[{idx + 1}/{num_files}] {os.path.basename(file_path)}",
                        end="",
                    )
                else:
                    print(f"\nProcessing: {os.path.basename(file_path)}")

            # Read and chunk this file
            source_filename = os.path.basename(file_path)

            source_metadata = {
                "source_type": file_source_type,
                "source_file": source_filename,
            }
            if file_source_url:
                source_metadata["source_url"] = file_source_url

            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()

            word_count = len(text.split())
            chunks = self.chunker.chunk_text(
                text, source_file=source_filename, metadata=source_metadata
            )

            # Generate embeddings for this file
            # Batching is handled internally by the embedding provider
            chunk_texts = [chunk.content for chunk in chunks]
            embeddings = self.embedding_provider.embed(chunk_texts, normalize=True)

            all_chunks.extend(chunks)
            all_embeddings.append(embeddings)

            total_chunks += len(chunks)
            total_words += word_count

            if verbose:
                if num_files > 1:
                    print(f" → {word_count:,} words, {len(chunks)} chunks ✓")
                else:
                    print(f"   Words: {word_count:,}")
                    print(f"   Chunks: {len(chunks)}")
                    print(f"   Embeddings: {embeddings.shape}")

        # Combine all embeddings
        combined_embeddings = np.vstack(all_embeddings)

        # Handle collection: append vs overwrite
        if append:
            # Append mode: if existing, use existing; else, create new
            try:
                collection = self.vector_repository.get_collection(name=collection_name)
                existing_count = collection.count()
                if verbose:
                    print(
                        f"   Appending to existing collection ({existing_count} existing chunks)"
                    )
            except:
                # Collection doesn't exist, create new
                collection = self.vector_repository.create_collection(
                    name=collection_name,
                    metadata={
                        "model": self.embedding_provider.get_model_name(),
                        "created_at": datetime.now().isoformat(),
                        "embedding_dim": str(self.embedding_provider.get_dimension()),
                        "description": "Multi-source RAG collection",
                    },
                )
                if verbose:
                    print(f"   Created new collection")
        else:
            # Overwrite mode: delete old and create new
            try:
                self.vector_repository.delete_collection(name=collection_name)
                if verbose:
                    print(f"   Deleted old collection '{collection_name}'")
            except:
                pass  # Collection didn't exist

            collection = self.vector_repository.create_collection(
                name=collection_name,
                metadata={
                    "model": self.embedding_provider.get_model_name(),
                    "created_at": datetime.now().isoformat(),
                    "embedding_dim": str(self.embedding_provider.get_dimension()),
                    "description": "Multi-source RAG collection",
                },
            )
            if verbose:
                print(f"   Created new collection '{collection_name}'")

        # Prepare data for ChromaDB
        ids = [chunk.chunk_id for chunk in all_chunks]
        documents = [chunk.content for chunk in all_chunks]
        metadatas = [chunk.metadata for chunk in all_chunks]
        embeddings_list = combined_embeddings.tolist()

        # Add to collection in batches
        # Use large batch size for ChromaDB (database writes, not embedding generation)
        chroma_batch_size = 5000
        for i in range(0, len(all_chunks), chroma_batch_size):
            end_idx = min(i + chroma_batch_size, len(all_chunks))
            self.vector_repository.add_vectors(
                collection=collection_name,
                ids=ids[i:end_idx],
                embeddings=embeddings_list[i:end_idx],
                documents=documents[i:end_idx],
                metadatas=metadatas[i:end_idx],
            )

        if verbose:
            print(f"   ✓ Saved {total_chunks} chunks to ChromaDB")

            # Summary
            print("\n" + "=" * 60)
            print("✅ Indexing complete!")
            print(f"   Files: {num_files}")
            print(f"   Total chunks: {total_chunks}")
            print(f"   Total words: {total_words:,}")
            print(f"   Collection: {collection_name}")
            print(f"   ChromaDB: {DEFAULT_CHROMA_DB_PATH}")
            print("=" * 60)

        return {
            "num_files": num_files,
            "total_chunks": total_chunks,
            "total_words": total_words,
            "collection_name": collection_name,
            "chroma_db_path": DEFAULT_CHROMA_DB_PATH,
        }
