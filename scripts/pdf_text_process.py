import os
from pathlib import Path
from typing import Optional

import pymupdf4llm


def extract_pdf_to_markdown(
    pdf_path: str | Path,
    output_path: Optional[str | Path] = None,
    page_chunks: bool = False,
    write_images: bool = False,
    image_path: Optional[str] = None,
    dpi: int = 150,
) -> str:
    """
    Extract text from PDF and convert to markdown format for RAG ingestion.

    This function uses pymupdf4llm to extract PDF content while preserving
    document structure (headings, lists, tables) in markdown format.

    Args:
        pdf_path: Path to the PDF file
        output_path: Optional path to save the cleaned markdown text
                    If None, auto-generates based on PDF filename
        page_chunks: If True, return list of page-wise markdown chunks
                    If False, return single markdown string
        write_images: If True, extract and save images from PDF
        image_path: Directory to save extracted images (required if write_images=True)
        dpi: Image resolution for extraction (default: 150)

    Returns:
        Cleaned markdown text as a string

    Example:
        >>> markdown_text = extract_pdf_to_markdown(
        ...     "data/leslie_cheung_bio.pdf",
        ...     output_path="data/leslie_cheung_bio_cleaned.md"
        ... )
    """
    # Convert to Path objects
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    # ------------------------------------------------------------
    # 1) Extract PDF to Markdown
    # ------------------------------------------------------------
    print(f"📖 Extracting text from: {pdf_path}")

    md_text = pymupdf4llm.to_markdown(
        str(pdf_path),
        page_chunks=page_chunks,
        write_images=write_images,
        image_path=image_path,
        dpi=dpi,
        show_progress=True,
    )

    # ------------------------------------------------------------
    # 2) Clean extracted text (optional post-processing)
    # ------------------------------------------------------------
    # Remove excessive blank lines (more than 2 consecutive newlines)
    cleaned_text = "\n".join(
        line
        for line in md_text.split("\n")
        if line.strip() or md_text.split("\n").count("\n") <= 2
    )

    # Normalize line breaks
    cleaned_text = "\n".join(line.rstrip() for line in cleaned_text.split("\n"))

    # ------------------------------------------------------------
    # 3) Save to file
    # ------------------------------------------------------------
    if output_path is None:
        # Auto-generate output path based on PDF filename
        output_path = pdf_path.parent / f"{pdf_path.stem}_cleaned.md"
    else:
        output_path = Path(output_path)

    # Create output directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save cleaned markdown
    output_path.write_text(cleaned_text, encoding="utf-8")

    # ------------------------------------------------------------
    # 4) Print statistics
    # ------------------------------------------------------------
    print(f"✅ Saved cleaned markdown to: {output_path}")
    print(f"📊 File size: {output_path.stat().st_size:,} bytes")
    print(f"📝 Total characters: {len(cleaned_text):,}")
    print(f"📄 Total lines: {len(cleaned_text.splitlines()):,}")

    # Count headings
    heading_count = sum(
        1 for line in cleaned_text.split("\n") if line.strip().startswith("#")
    )
    print(f"📑 Markdown headings found: {heading_count}")

    return cleaned_text


def preview_pdf_structure(pdf_path: str | Path, max_lines: int = 50) -> None:
    """
    Preview the structure of extracted PDF markdown (first N lines).

    Useful for understanding the document structure before full processing.

    Args:
        pdf_path: Path to the PDF file
        max_lines: Maximum number of lines to preview (default: 50)
    """
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    print(f"📖 Previewing structure of: {pdf_path}\n")

    # Extract just the first page to preview
    md_text = pymupdf4llm.to_markdown(
        str(pdf_path),
        page_chunks=False,
        write_images=False,
        show_progress=False,
    )

    lines = md_text.split("\n")[:max_lines]

    print("=" * 80)
    print("PREVIEW (first {} lines)".format(max_lines))
    print("=" * 80)
    print("\n".join(lines))
    print("=" * 80)
    print(f"\n... (showing {len(lines)} of {len(md_text.splitlines())} total lines)")


# ------------------------------------------------------------
# Example usage
# ------------------------------------------------------------
if __name__ == "__main__":
    # Path to PDF file
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    pdf_path = project_root / "data" / "leslie_cheung_bio.pdf"

    # Option 1: Preview structure first
    print("=" * 80)
    print("STEP 1: Preview PDF Structure")
    print("=" * 80)
    try:
        preview_pdf_structure(pdf_path, max_lines=100)
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("\nPlease ensure the PDF file exists at:")
        print(f"  {pdf_path}")
        exit(1)

    print("\n" + "=" * 80)
    print("STEP 2: Extract Full PDF to Markdown")
    print("=" * 80)

    # Option 2: Extract full PDF
    markdown_text = extract_pdf_to_markdown(
        pdf_path=pdf_path,
        output_path=None,  # Auto-generate output path
        page_chunks=False,  # Single document (not page-by-page)
        write_images=False,  # Skip images for text-only RAG
    )

    print("\n" + "=" * 80)
    print("STEP 3: Extraction Complete")
    print("=" * 80)
    print("You can now index this file using:")
    print(f"  semantic-index --input data/{pdf_path.stem}_cleaned.md")
