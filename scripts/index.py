#!/usr/bin/env python3
"""
Document Indexing Script

Index documents for semantic search.
"""

import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from semantic_search import DocumentIndexer


def main():
    """Main function to index documents."""
    import argparse

    # Get project root (parent of scripts directory)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)

    default_input = os.path.join(project_root, "data", "alice.txt")
    default_output = os.path.join(project_root, ".cache", "alice_index.pkl")

    parser = argparse.ArgumentParser(description="Index documents for semantic search")
    parser.add_argument(
        "input_file",
        nargs="?",
        default=default_input,
        help=f"Path to document to index (default: {default_input})",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=default_output,
        help=f"Output index file (default: {default_output})",
    )
    parser.add_argument(
        "-w",
        "--words",
        type=int,
        default=400,
        help="Target words per chunk (default: 400)",
    )
    parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for encoding (default: 32)",
    )

    args = parser.parse_args()

    # Create cache directory if it doesn't exist
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Create indexer
    indexer = DocumentIndexer(target_words=args.words, batch_size=args.batch_size)

    # Index document
    stats = indexer.index_document(args.input_file, args.output)

    print("\n💡 Next steps:")
    print(f"   - Run: python scripts/search_cli.py '{args.output}'")
    print("   - Or use the MCP server for agentic RAG")


if __name__ == "__main__":
    main()
