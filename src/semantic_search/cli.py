"""
CLI Commands for Semantic Search

Provides command-line interfaces for indexing and searching.
"""

import argparse
import os
import sys
from pathlib import Path

from .embeddings import SentenceTransformerProvider
from .indexer import DocumentIndexer
from .orchestrator import QueryOrchestrator


def index_main():
    """Main entry point for semantic-index CLI command."""
    # Get project root for defaults
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))

    default_chroma_db = os.path.join(project_root, ".chroma")

    parser = argparse.ArgumentParser(
        description="Index one or multiple documents for semantic search using structured file list"
    )
    parser.add_argument(
        "--files",
        required=True,
        help='Path to JSON file or JSON string with file list. Format: {"files": [{"path": "...", "source_type": "...", "source_url": "..."}]}',
    )
    parser.add_argument(
        "-c",
        "--collection",
        default="leslie_knowledge",
        help="ChromaDB collection name (default: leslie_knowledge)",
    )
    parser.add_argument(
        "--chroma-db",
        default=default_chroma_db,
        help=f"ChromaDB directory path (default: {default_chroma_db})",
    )
    parser.add_argument(
        "-a",
        "--append",
        action="store_true",
        help="Append files to existing collection (default: create new collection, overwriting if exists)",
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
        default=1000,
        help="Batch size for encoding (default: 1000)",
    )

    args = parser.parse_args()

    # Parse files JSON (either path to file or JSON string)
    import json

    try:
        # Try to load as JSON file first
        if os.path.exists(args.files):
            with open(args.files, "r") as f:
                files_config = json.load(f)
        else:
            # Try to parse as JSON string
            files_config = json.loads(args.files)
    except json.JSONDecodeError as e:
        print(f"❌ Error: Invalid JSON format: {e}", file=sys.stderr)
        print(
            'Expected format: {"files": [{"path": "...", "source_type": "...", "source_url": "..."}]}',
            file=sys.stderr,
        )
        return 1
    except Exception as e:
        print(f"❌ Error reading files config: {e}", file=sys.stderr)
        return 1

    # Validate structure
    if "files" not in files_config or not isinstance(files_config["files"], list):
        print("❌ Error: JSON must contain 'files' array", file=sys.stderr)
        return 1

    if not files_config["files"]:
        print("❌ Error: No files specified in JSON", file=sys.stderr)
        return 1

    # Convert JSON "path" to "filepath" for indexer
    files_list = []
    for idx, file_info in enumerate(files_config["files"]):
        if "path" not in file_info or "source_type" not in file_info:
            print(
                f"❌ Error: File {idx} missing required 'path' or 'source_type'",
                file=sys.stderr,
            )
            return 1

        files_list.append(
            {
                "filepath": file_info["path"],
                "source_type": file_info["source_type"],
                "source_url": file_info.get("source_url"),  # Optional
            }
        )

    # Create default embedding provider
    embedding_provider = SentenceTransformerProvider()

    # Create indexer with embedding provider
    indexer = DocumentIndexer(
        embedding_provider=embedding_provider,
        target_words=args.words,
        max_words=args.max_words,
        min_words=args.min_words,
        batch_size=args.batch_size,
    )

    try:
        # Call indexer with structured file list
        indexer.index_document(
            files=files_list,
            collection_name=args.collection,
            chroma_db_path=args.chroma_db,
            append=args.append,
        )

        print("\n💡 Next steps:")
        print(
            f"   - Run: semantic-search --collection {args.collection} --chroma-db {args.chroma_db}"
        )
        print("   - Or use the MCP server for agentic RAG")

        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        return 1


def search_main():
    """Main entry point for semantic-search CLI command."""
    # Get project root for defaults
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))

    default_chroma_db = os.path.join(project_root, ".chroma")

    parser = argparse.ArgumentParser(
        description="Semantic search through indexed documents"
    )
    parser.add_argument(
        "-c",
        "--collection",
        default="wikipedia",
        help="ChromaDB collection name (default: wikipedia)",
    )
    parser.add_argument(
        "--chroma-db",
        default=default_chroma_db,
        help=f"ChromaDB directory path (default: {default_chroma_db})",
    )
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=5,
        help="Number of results to return (default: 5)",
    )

    args = parser.parse_args()

    # Load orchestrator with default provider
    try:
        orchestrator = QueryOrchestrator(
            collection_name=args.collection,
            chroma_db_path=args.chroma_db,
        )
        orchestrator.load()
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        print(f"\n💡 Run 'semantic-index' first to create an index", file=sys.stderr)
        return 1

    metadata = orchestrator._get_search_metadata()

    print("\n🔍 Semantic Search")
    print("=" * 60)
    print(f"Collection: {args.collection}")
    print(f"ChromaDB: {args.chroma_db}")
    print(f"Chunks: {metadata['num_chunks']}")
    print("=" * 60)
    print("\nEnter your query (or 'quit' to exit):\n")

    # Interactive search loop
    while True:
        try:
            query = input("Query: ").strip()

            if not query or query.lower() in ["quit", "exit", "q"]:
                print("\n👋 Goodbye!")
                break

            # Perform search using orchestrator
            search_result = orchestrator.query(query, top_k=args.top_k)
            results = search_result["results"]

            # Display results
            print()
            print(orchestrator.format_results(query, results))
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
