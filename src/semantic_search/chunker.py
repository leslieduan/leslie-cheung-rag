"""
Document Chunker

Splits Wikipedia documents into chunks using section structure and paragraph boundaries.
Fast and efficient chunking without requiring ML models.
"""

import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Chunk:
    """Represents a text chunk with metadata."""

    content: str
    metadata: dict
    chunk_id: str


class DocumentChunker:
    """Chunks Wikipedia documents using section structure and paragraph boundaries."""

    def __init__(
        self,
        target_words: int = 400,
        max_words: int = 600,
        min_words: int = 50,
    ):
        """
        Initialize the chunker.

        Args:
            target_words: Target number of words per chunk
            max_words: Maximum words before forcing a split
            min_words: Minimum words for a valid chunk
        """
        self.target_words = target_words
        self.max_words = max_words
        self.min_words = min_words

    def chunk_text(
        self, text: str, source_file: str = "unknown", metadata: Optional[dict] = None
    ) -> List[Chunk]:
        """
        Chunk Wikipedia document using section structure and paragraph boundaries.

        Uses Wikipedia's natural section divisions and respects paragraph breaks.
        For large sections, splits by paragraphs to maintain target chunk size.
        Small sections are accumulated together to meet minimum size requirements.

        Args:
            text: The Wikipedia cleaned text to chunk
            source_file: Source filename for metadata
            metadata: Additional metadata to include

        Returns:
            List of Chunk objects
        """
        chunks = []
        sections = self._split_into_sections(text)

        # Accumulator for small sections
        small_section_accumulator = []
        small_section_titles = []
        accumulated_words = 0

        for section_title, section_text in sections:
            section_words = self._count_words(section_text)

            # Small section? Accumulate until min_words
            if section_words < self.min_words:
                small_section_accumulator.append(section_text)
                small_section_titles.append(section_title)
                accumulated_words += section_words

                # If accumulated sections meet minimum, create chunk
                if accumulated_words >= self.min_words:
                    combined_title = " + ".join(small_section_titles)
                    combined_content = "\n\n".join(small_section_accumulator)
                    chunk = self._create_chunk(
                        content=combined_content,
                        chunk_index=len(chunks),
                        source_file=source_file,
                        chapter=combined_title,
                        metadata=metadata,
                    )
                    chunks.append(chunk)
                    # Reset accumulator
                    small_section_accumulator = []
                    small_section_titles = []
                    accumulated_words = 0
                continue

            # If we have accumulated small sections, add them first
            # But only if they meet min_words (otherwise keep accumulating)
            if small_section_accumulator and accumulated_words >= self.min_words:
                combined_title = " + ".join(small_section_titles)
                combined_content = "\n\n".join(small_section_accumulator)
                chunk = self._create_chunk(
                    content=combined_content,
                    chunk_index=len(chunks),
                    source_file=source_file,
                    chapter=combined_title,
                    metadata=metadata,
                )
                chunks.append(chunk)
                # Reset accumulator
                small_section_accumulator = []
                small_section_titles = []
                accumulated_words = 0

            # Medium section? Keep as single chunk
            if section_words <= self.max_words:
                chunk = self._create_chunk(
                    content=section_text,
                    chunk_index=len(chunks),
                    source_file=source_file,
                    chapter=section_title,
                    metadata=metadata,
                )
                chunks.append(chunk)
                continue

            # Large section? Split by paragraphs
            paragraphs = [p.strip() for p in section_text.split("\n\n") if p.strip()]
            current = []
            current_words = 0

            for para in paragraphs:
                para_words = self._count_words(para)

                # Skip very short paragraphs
                if para_words < 10:
                    continue

                # Would adding this paragraph exceed max?
                if current_words + para_words > self.max_words and current:
                    # Save current chunk
                    chunk = self._create_chunk(
                        content="\n\n".join(current),
                        chunk_index=len(chunks),
                        source_file=source_file,
                        chapter=section_title,
                        metadata=metadata,
                    )
                    chunks.append(chunk)
                    current = [para]
                    current_words = para_words
                # Have we reached target size?
                elif current_words + para_words >= self.target_words and current:
                    # Add this paragraph and create chunk
                    current.append(para)
                    chunk = self._create_chunk(
                        content="\n\n".join(current),
                        chunk_index=len(chunks),
                        source_file=source_file,
                        chapter=section_title,
                        metadata=metadata,
                    )
                    chunks.append(chunk)
                    current = []
                    current_words = 0
                else:
                    # Accumulate paragraph
                    current.append(para)
                    current_words += para_words

            # Add remaining paragraphs if they meet minimum
            if current:
                combined = "\n\n".join(current)
                if self._count_words(combined) >= self.min_words:
                    chunk = self._create_chunk(
                        content=combined,
                        chunk_index=len(chunks),
                        source_file=source_file,
                        chapter=section_title,
                        metadata=metadata,
                    )
                    chunks.append(chunk)

        # Add any remaining accumulated small sections at the end
        if small_section_accumulator:
            combined_title = " + ".join(small_section_titles)
            combined_content = "\n\n".join(small_section_accumulator)
            chunk = self._create_chunk(
                content=combined_content,
                chunk_index=len(chunks),
                source_file=source_file,
                chapter=combined_title,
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
                        # Keep ALL lines including empty ones (for paragraph breaks)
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
