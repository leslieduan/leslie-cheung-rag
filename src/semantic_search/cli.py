"""
CLI Commands for Semantic Search

Provides command-line interfaces for indexing and searching.
"""

import argparse
import os
import sys

from .indexer import DocumentIndexer
from .searcher import SemanticSearcher


def index_main():
    """Main entry point for semantic-index CLI command."""
    # Get project root for defaults
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))

    default_input = os.path.join(project_root, "data", "Leslie_Cheung_cleaned.txt")
    default_output = os.path.join(project_root, ".cache", "leslie_cheung_index.pkl")

    parser = argparse.ArgumentParser(
        description="Index Wikipedia documents for semantic search"
    )
    parser.add_argument(
        "input_file",
        nargs="?",
        default=default_input,
        help=f"Path to Wikipedia cleaned text file (default: {default_input})",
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
        "--max-words",
        type=int,
        default=600,
        help="Maximum words before forcing a split (default: 600)",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=50,
        help="Minimum words for a valid chunk (default: 50)",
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

    # Create indexer and index document
    indexer = DocumentIndexer(
        target_words=args.words,
        max_words=args.max_words,
        min_words=args.min_words,
        batch_size=args.batch_size,
    )

    try:
        stats = indexer.index_document(args.input_file, args.output)

        print("\n💡 Next steps:")
        print(f"   - Run: semantic-search")
        print("   - Or use the MCP server for agentic RAG")

        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        return 1


def search_main():
    """Main entry point for semantic-search CLI command."""
    # Get project root for defaults
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))

    default_index = os.path.join(project_root, ".cache", "leslie_cheung_index.pkl")

    parser = argparse.ArgumentParser(
        description="Semantic search through indexed documents"
    )
    parser.add_argument(
        "-i",
        "--index",
        default=default_index,
        help=f"Path to index file (default: {default_index})",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=5,
        help="Number of results to return (default: 5)",
    )

    args = parser.parse_args()

    # Load searcher
    try:
        searcher = SemanticSearcher(args.index)
        searcher.load()
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        print(f"\n💡 Run 'semantic-index' first to create an index", file=sys.stderr)
        return 1

    print("\n🔍 Semantic Search")
    print("=" * 60)
    print(f"Index: {args.index}")
    print(f"Chunks: {len(searcher.index_data['chunks'])}")
    print("=" * 60)
    print("\nEnter your query (or 'quit' to exit):\n")

    # Interactive search loop
    while True:
        try:
            query = input("Query: ").strip()

            if not query or query.lower() in ["quit", "exit", "q"]:
                print("\n👋 Goodbye!")
                break

            # Perform search
            results = searcher.search(query, top_k=args.top_k)

            # Display results
            print()
            print(searcher.format_results(query, results))
            print()

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n", file=sys.stderr)

    return 0


if __name__ == "__main__":
    # For testing
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "search":
        sys.exit(search_main())
    else:
        sys.exit(index_main())
