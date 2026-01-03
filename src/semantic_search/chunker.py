"""
Document Chunker

Splits markdown documents into chunks using heading structure and paragraph boundaries.
Supports markdown from both Wikipedia and PDF sources.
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
    """
    Chunks markdown documents using heading structure and paragraph boundaries.

    Works with markdown from both Wikipedia and PDF sources.
    """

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
        Chunk markdown document using heading structure and paragraph boundaries.

        Uses document's natural heading divisions (# headings) and respects paragraph breaks.
        For large sections, splits by paragraphs to maintain target chunk size.
        Small sections are accumulated together to meet minimum size requirements.

        Args:
            text: The markdown text to chunk
            source_file: Source filename for metadata
            metadata: Additional metadata to include (e.g., source_type, source_url)

        Returns:
            List of Chunk objects
        """
        chunks = []

        # Split into sections based on markdown headings
        sections = self._split_into_markdown_sections(text)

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

    def _split_into_markdown_sections(self, text: str) -> List[tuple]:
        """
        Split markdown text into sections based on headings.

        Supports # (H1), ## (H2), ### (H3), etc.

        Format:
            # Main Heading
            Content here...

            ## Subheading
            More content...

        Returns:
            List of (section_title, section_text) tuples
        """
        sections = []
        lines = text.split("\n")

        current_title = "Introduction"
        current_content = []

        for line in lines:
            # Check if line is a markdown heading
            heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)

            if heading_match:
                # Save previous section if it has content
                if current_content:
                    section_text = "\n".join(current_content).strip()
                    if section_text:
                        sections.append((current_title, section_text))

                # Start new section
                current_title = heading_match.group(2).strip()
                current_content = []
            else:
                # Add to current section content
                current_content.append(line)

        # Add final section
        if current_content:
            section_text = "\n".join(current_content).strip()
            if section_text:
                sections.append((current_title, section_text))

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
