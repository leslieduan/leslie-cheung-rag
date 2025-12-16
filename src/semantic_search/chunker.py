"""
Document Chunker

Splits large text documents into smaller chunks for embedding and semantic search.
Supports semantic chunking strategies.
"""

import re
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""

    content: str
    metadata: dict
    chunk_id: str


class DocumentChunker:
    """Chunks Wikipedia documents using semantic similarity for topic boundary detection."""

    def __init__(
        self,
        target_words: int = 400,
        max_words: int = 600,
        min_words: int = 50,
        similarity_threshold: float = 0.5,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        """
        Initialize the semantic chunker.

        Args:
            target_words: Target number of words per chunk
            max_words: Maximum words before forcing a split
            min_words: Minimum words for a valid chunk
            similarity_threshold: Threshold for semantic boundary detection
            model_name: Sentence transformer model for semantic chunking
        """
        self.target_words = target_words
        self.max_words = max_words
        self.min_words = min_words
        self.similarity_threshold = similarity_threshold

        print(f"Loading model for semantic chunking: {model_name}")
        self.model = SentenceTransformer(model_name)

    def chunk_text(
        self, text: str, source_file: str = "unknown", metadata: Optional[dict] = None
    ) -> List[Chunk]:
        """
        Semantic chunking based on topic coherence.

        Uses sentence embeddings to detect topic boundaries by measuring
        similarity between adjacent sentences. Creates chunks when similarity drops.
        """
        chunks = []

        # Split text into sections (Wikipedia cleaned format has === markers)
        sections = self._split_into_sections(text)

        for section_title, section_text in sections:
            # Split section into sentences
            sentences = self._split_sentences(section_text)

            if not sentences:
                continue

            # Embed all sentences at once (batch processing)
            print(f"  Processing section: {section_title} ({len(sentences)} sentences)")
            embeddings = self.model.encode(
                sentences,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            # Calculate similarity distances between adjacent sentences
            similarities = []
            for i in range(len(embeddings) - 1):
                similarity = np.dot(embeddings[i], embeddings[i + 1])
                similarities.append(similarity)

            # Find chunk boundaries where similarity drops
            current_chunk_sentences = [sentences[0]]
            current_words = self._count_words(sentences[0])

            for i in range(1, len(sentences)):
                sentence_words = self._count_words(sentences[i])

                # Check if we should create a boundary
                should_split = False

                # Similarity-based boundary
                if similarities[i - 1] < self.similarity_threshold:
                    should_split = True

                # Force split if max words exceeded
                if current_words + sentence_words > self.max_words:
                    should_split = True

                # Don't split if below min words (unless similarity is very low)
                if (
                    current_words < self.min_words
                    and similarities[i - 1] >= self.similarity_threshold * 0.7
                ):
                    should_split = False

                if should_split and current_chunk_sentences:
                    # Create chunk from accumulated sentences
                    chunk_content = " ".join(current_chunk_sentences)
                    if self._count_words(chunk_content) >= self.min_words:
                        chunk = self._create_chunk(
                            content=chunk_content.strip(),
                            chunk_index=len(chunks),
                            source_file=source_file,
                            chapter=section_title,
                            metadata=metadata,
                        )
                        chunks.append(chunk)

                    # Start new chunk
                    current_chunk_sentences = [sentences[i]]
                    current_words = sentence_words
                else:
                    # Add sentence to current chunk
                    current_chunk_sentences.append(sentences[i])
                    current_words += sentence_words

            # Add final chunk from this section
            if current_chunk_sentences:
                chunk_content = " ".join(current_chunk_sentences)
                if self._count_words(chunk_content) >= self.min_words:
                    chunk = self._create_chunk(
                        content=chunk_content.strip(),
                        chunk_index=len(chunks),
                        source_file=source_file,
                        chapter=section_title,
                        metadata=metadata,
                    )
                    chunks.append(chunk)

        return chunks

    def _split_into_sections(self, text: str) -> List[tuple]:
        """
        Split text into sections based on Wikipedia cleaned format.

        Format:
            ================================================================================
            Section Title
            ================================================================================

            Section content...

        Returns:
            List of (section_title, section_text) tuples
        """
        sections = []
        lines = text.split("\n")
        i = 0

        while i < len(lines):
            line = lines[i]

            # Check if this is a section marker (=== line)
            if line.startswith("=" * 10):
                # Next line should be the title
                if i + 1 < len(lines):
                    title = lines[i + 1].strip()

                    # Skip the title line and the closing === line
                    i += 2
                    if i < len(lines) and lines[i].startswith("=" * 10):
                        i += 1  # Skip closing ===

                    # Collect content until next section or end
                    content_lines = []
                    while i < len(lines):
                        if lines[i].startswith("=" * 10):
                            # Found next section, don't increment i
                            break
                        if lines[i].strip():  # Skip empty lines at boundaries
                            content_lines.append(lines[i])
                        i += 1

                    # Add section if it has content
                    if content_lines:
                        section_text = "\n".join(content_lines).strip()
                        if section_text:
                            sections.append((title, section_text))

                    # Don't increment i here, we're already at the next section
                    continue

            i += 1

        return sections

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitter (splits on . ! ?)
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _count_words(self, text: str) -> int:
        """Count words in text."""
        return len(text.split())

    def _create_chunk(
        self,
        content: str,
        chunk_index: int,
        source_file: str,
        chapter: str,
        metadata: Optional[dict] = None,
    ) -> Chunk:
        """Create a Chunk object with metadata."""
        chunk_id = f"{source_file}_chunk_{chunk_index:04d}"

        chunk_metadata = {
            "source_file": source_file,
            "chunk_index": chunk_index,
            "chapter": chapter,
            "word_count": self._count_words(content),
            "char_count": len(content),
        }

        # Add any additional metadata
        if metadata:
            chunk_metadata.update(metadata)

        return Chunk(content=content, metadata=chunk_metadata, chunk_id=chunk_id)
