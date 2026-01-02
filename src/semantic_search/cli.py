"""
CLI Commands for Semantic Search

Provides command-line interfaces for indexing and searching.
"""

import argparse
import os
import sys

from .embeddings import SentenceTransformerProvider
from .indexer import DocumentIndexer
from .orchestrator import QueryOrchestrator


def index_main():
    """Main entry point for semantic-index CLI command."""
    # Get project root for defaults
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(script_dir))

    default_input = os.path.join(project_root, "data", "Leslie_Cheung_cleaned.txt")
    default_chroma_db = os.path.join(project_root, ".chroma")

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
    parser.add_argument(
        "-m",
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Embedding model to use (default: sentence-transformers/all-MiniLM-L6-v2)",
    )

    args = parser.parse_args()

    # Create embedding provider
    embedding_provider = SentenceTransformerProvider(model_name=args.model)

    # Create indexer with embedding provider
    indexer = DocumentIndexer(
        embedding_provider=embedding_provider,
        target_words=args.words,
        max_words=args.max_words,
        min_words=args.min_words,
        batch_size=args.batch_size,
    )

    try:
        stats = indexer.index_document(
            args.input_file,
            collection_name=args.collection,
            chroma_db_path=args.chroma_db,
        )

        print("\n💡 Next steps:")
        print(
            f"   - Run: semantic-search --collection {args.collection} --chroma-db {args.chroma_db}"
        )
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
    parser.add_argument(
        "-m",
        "--model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Embedding model to use (default: sentence-transformers/all-MiniLM-L6-v2)",
    )

    args = parser.parse_args()

    # Create embedding provider
    embedding_provider = SentenceTransformerProvider(model_name=args.model)

    # Load orchestrator
    try:
        orchestrator = QueryOrchestrator(
            collection_name=args.collection,
            chroma_db_path=args.chroma_db,
            embedding_provider=embedding_provider,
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
