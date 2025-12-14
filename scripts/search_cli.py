#!/usr/bin/env python3
"""
Semantic Search CLI

Interactive command-line interface for semantic search.
"""

import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from semantic_search import SemanticSearcher


def main():
    """Main function for search CLI."""
    import argparse

    # Get project root (parent of scripts directory)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    default_index = os.path.join(project_root, ".cache", "alice_index.pkl")

    parser = argparse.ArgumentParser(description="Semantic search CLI")
    parser.add_argument(
        "-i",
        "--index",
        default=default_index,
        help=f"Path to index file (default: {default_index})",
    )
    parser.add_argument(
        "query", nargs="*", help="Search query (optional, interactive if not provided)"
    )
    parser.add_argument(
        "-k", "--top-k", type=int, default=5, help="Number of results (default: 5)"
    )

    args = parser.parse_args()

    # Create searcher
    searcher = SemanticSearcher(args.index)
    searcher.load()

    # If query provided as arguments, run single query
    if args.query:
        query = " ".join(args.query)
        results = searcher.search(query, top_k=args.top_k)
        print(searcher.format_results(query, results))
        return

    # Interactive mode
    print("=" * 80)
    print("Interactive Semantic Search")
    print("=" * 80)
    print("Type your query (or 'quit' to exit)")
    print()

    while True:
        try:
            query = input("Search> ").strip()

            if not query:
                continue

            if query.lower() in ["quit", "exit", "q"]:
                print("\nGoodbye! 👋")
                break

            # Search
            results = searcher.search(query, top_k=args.top_k)

            # Display results
            print()
            print(searcher.format_results(query, results))

        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()
