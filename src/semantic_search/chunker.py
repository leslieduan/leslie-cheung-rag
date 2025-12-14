"""
Document Chunker

Splits large text documents into smaller chunks for embedding and semantic search.
Uses paragraph-based chunking with sentence-level splitting for large paragraphs.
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
    """Chunks documents into smaller pieces for semantic search."""

    def __init__(
        self,
        target_words: int = 400,
        max_words: int = 600,
        min_words: int = 50,
        overlap_words: int = 100,
    ):
        """
        Initialize the chunker.

        Args:
            target_words: Target number of words per chunk
            max_words: Maximum words before forcing a split
            min_words: Minimum words for a valid chunk
            overlap_words: Number of words to overlap between chunks
        """
        self.target_words = target_words
        self.max_words = max_words
        self.min_words = min_words
        self.overlap_words = overlap_words

    def chunk_text(
        self, text: str, source_file: str = "unknown", metadata: Optional[dict] = None
    ) -> List[Chunk]:
        """
        Chunk a text document into smaller pieces.

        Args:
            text: The text to chunk
            source_file: Source filename for metadata
            metadata: Additional metadata to include

        Returns:
            List of Chunk objects
        """
        # Split into paragraphs
        paragraphs = self._split_paragraphs(text)

        # Detect chapter markers and combine chapter + title
        paragraphs_with_chapters = self._add_chapter_info(paragraphs)

        # Combine paragraphs to reach target chunk size
        chunks = []
        current_chapter = "Unknown"
        current_buffer = []
        current_words = 0
        overlap_text = ""

        for para, chapter_info in paragraphs_with_chapters:
            # New chapter detected
            if chapter_info:
                # Save any buffered content first
                if current_buffer:
                    combined = " ".join(current_buffer)
                    if self._count_words(combined) >= self.min_words:
                        chunk = self._create_chunk(
                            content=combined.strip(),
                            chunk_index=len(chunks),
                            source_file=source_file,
                            chapter=current_chapter,
                            metadata=metadata,
                        )
                        chunks.append(chunk)
                        overlap_text = self._get_overlap_text(combined)
                    current_buffer = []
                    current_words = 0

                # Update chapter
                current_chapter = chapter_info
                continue

            word_count = self._count_words(para)

            # Skip very short paragraphs (but add to buffer if we have content)
            if word_count < 10:
                continue

            # Add to buffer
            current_buffer.append(para)
            current_words += word_count

            # Check if we've reached target size
            if current_words >= self.target_words:
                # Combine buffered paragraphs
                combined = " ".join(current_buffer)

                # Add overlap from previous chunk
                if overlap_text:
                    combined = overlap_text + " " + combined

                # If too large, split by sentences
                if self._count_words(combined) > self.max_words:
                    sentences = self._split_sentences(combined)
                    sub_chunks = self._group_sentences(sentences)

                    for sub_chunk in sub_chunks:
                        if self._count_words(sub_chunk) >= self.min_words:
                            chunk = self._create_chunk(
                                content=sub_chunk.strip(),
                                chunk_index=len(chunks),
                                source_file=source_file,
                                chapter=current_chapter,
                                metadata=metadata,
                            )
                            chunks.append(chunk)

                    # Get overlap from last sub-chunk
                    if sub_chunks:
                        overlap_text = self._get_overlap_text(sub_chunks[-1])
                else:
                    # Create chunk from combined paragraphs
                    chunk = self._create_chunk(
                        content=combined.strip(),
                        chunk_index=len(chunks),
                        source_file=source_file,
                        chapter=current_chapter,
                        metadata=metadata,
                    )
                    chunks.append(chunk)
                    overlap_text = self._get_overlap_text(combined)

                # Reset buffer
                current_buffer = []
                current_words = 0

        # Process any remaining buffered content
        if current_buffer:
            combined = " ".join(current_buffer)
            if overlap_text:
                combined = overlap_text + " " + combined

            if self._count_words(combined) >= self.min_words:
                chunk = self._create_chunk(
                    content=combined.strip(),
                    chunk_index=len(chunks),
                    source_file=source_file,
                    chapter=current_chapter,
                    metadata=metadata,
                )
                chunks.append(chunk)

        return chunks

    def _split_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs."""
        # Split on double newlines
        paragraphs = re.split(r"\n\s*\n", text)
        # Clean whitespace
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        return paragraphs

    def _add_chapter_info(self, paragraphs: List[str]) -> List[tuple]:
        """
        Detect chapter headers and combine with titles.

        Returns:
            List of (paragraph, chapter_name) tuples.
            chapter_name is None for regular paragraphs.
        """
        result = []
        # Match "CHAPTER X." possibly followed by title on same or next line
        chapter_pattern = re.compile(
            r"^CHAPTER\s+[IVXLCDM]+\.?\s*", re.IGNORECASE | re.MULTILINE
        )
        i = 0

        while i < len(paragraphs):
            para = paragraphs[i]

            # Check if paragraph starts with chapter marker
            match = chapter_pattern.match(para.strip())
            if match:
                # Extract chapter marker
                chapter_marker = match.group(0).strip()

                # Check if title is on the same paragraph (after the marker)
                remaining = para[match.end() :].strip()
                if remaining:
                    # Title is on same line or paragraph
                    lines = remaining.split("\n")
                    title = lines[0].strip()
                    if title and len(title.split()) < 20:
                        chapter_name = f"{chapter_marker} {title}"
                    else:
                        chapter_name = chapter_marker
                else:
                    # Check next paragraph for title
                    if i + 1 < len(paragraphs):
                        next_para = paragraphs[i + 1].strip()
                        if next_para and len(next_para.split()) < 20:
                            chapter_name = f"{chapter_marker} {next_para}"
                            result.append((para, chapter_name))
                            i += 2  # Skip both
                            continue

                    chapter_name = chapter_marker

                result.append((para, chapter_name))
                i += 1
            else:
                result.append((para, None))
                i += 1

        return result

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitter (splits on . ! ?)
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def _group_sentences(self, sentences: List[str]) -> List[str]:
        """Group sentences into chunks of target size."""
        chunks = []
        current_chunk = []
        current_words = 0

        for sentence in sentences:
            sentence_words = self._count_words(sentence)

            # If adding this sentence exceeds max, save current chunk
            if current_words + sentence_words > self.max_words and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_words = 0

            current_chunk.append(sentence)
            current_words += sentence_words

            # If we've reached target size, save chunk
            if current_words >= self.target_words:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
                current_words = 0

        # Add remaining sentences
        if current_chunk:
            chunks.append(" ".join(current_chunk))

        return chunks

    def _get_overlap_text(self, text: str) -> str:
        """Get the last N words for overlap."""
        words = text.split()
        if len(words) <= self.overlap_words:
            return text

        # Take last overlap_words words
        overlap = words[-self.overlap_words :]
        return " ".join(overlap)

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
