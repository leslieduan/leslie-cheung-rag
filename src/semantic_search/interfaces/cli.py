"""
CLI Commands for Semantic Search

Provides command-line interfaces for indexing and searching.
"""

import argparse
import sys

from semantic_search.constants import (
    DEFAULT_CHROMA_DB_PATH,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_INDEX_FILES,
    DEFAULT_MAX_WORDS,
    DEFAULT_MIN_WORDS,
    DEFAULT_OVERLAP_WORDS,
    DEFAULT_TARGET_WORDS,
)
from semantic_search.core.indexer import DocumentIndexer
from semantic_search.core.orchestrator import create_query_orchestrator
from semantic_search.core.vector_repositories import create_vector_repository
from semantic_search.models.embeddings import (
    SentenceTransformerModels,
    create_embedding_provider,
)


def index_main():
    """Main entry point for semantic-index CLI command."""
    parser = argparse.ArgumentParser(
        description="Index one or multiple documents for semantic search using structured file list"
    )
    parser.add_argument(
        "--files",
        default=DEFAULT_INDEX_FILES,
        help='Path to JSON file or JSON string with file list. Format: {"files": [{"path": "...", "source_type": "...", "source_url": "..."}]}. If not provided, uses default files from constants.',
    )
    parser.add_argument(
        "-a",
        "--append",
        action="store_true",
        help="Append files to existing collection (default: create new collection, overwriting if exists)",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default=DEFAULT_COLLECTION_NAME,
        help=f"Collection name (default: {DEFAULT_COLLECTION_NAME})",
    )
    parser.add_argument(
        "--chroma-db-path",
        type=str,
        default=DEFAULT_CHROMA_DB_PATH,
        help=f"Chroma DB path (default: {DEFAULT_CHROMA_DB_PATH})",
    )
    parser.add_argument(
        "-w",
        "--words",
        type=int,
        default=DEFAULT_TARGET_WORDS,
        help=f"Target words per chunk (default: {DEFAULT_TARGET_WORDS})",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=DEFAULT_MAX_WORDS,
        help=f"Maximum words before forcing a split (default: {DEFAULT_MAX_WORDS})",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=DEFAULT_MIN_WORDS,
        help=f"Minimum words for a valid chunk (default: {DEFAULT_MIN_WORDS})",
    )
    parser.add_argument(
        "--overlap-words",
        type=int,
        default=DEFAULT_OVERLAP_WORDS,
        help=f"Words to overlap between consecutive chunks (default: {DEFAULT_OVERLAP_WORDS})",
    )
    parser.add_argument(
        "-b",
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for embedding generation (default: 32, controls GPU/CPU memory usage)",
    )

    args = parser.parse_args()

    import json

    # Parse files argument - handle both dict (from default) and string (from user)
    if isinstance(args.files, dict):
        # Already a dict from default constant
        files_config = args.files
    elif isinstance(args.files, str):
        # Parse JSON string provided by user
        try:
            files_config = json.loads(args.files)
        except json.JSONDecodeError as e:
            print(f"❌ Error: Invalid JSON format: {e}", file=sys.stderr)
            print(
                'Expected format: {"files": [{"path": "...", "source_type": "...", "source_url": "..."}]}',
                file=sys.stderr,
            )
            return 1
    else:
        print("❌ Error: Invalid files argument type", file=sys.stderr)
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

    embedding_provider = create_embedding_provider(
        "sentencetransformer",
        model_name=SentenceTransformerModels.BGE_LARGE_EN_V1_5,
        batch_size=args.batch_size,
    )

    vector_repository = create_vector_repository(
        "chromadb", db_path=args.chroma_db_path
    )

    indexer = DocumentIndexer(
        embedding_provider=embedding_provider,
        vector_repository=vector_repository,
        target_words=args.words,
        max_words=args.max_words,
        min_words=args.min_words,
        overlap_words=args.overlap_words,
    )

    try:
        # Call indexer with structured file list
        indexer.index_document(
            files=files_list,
            collection_name=args.collection_name,
            append=args.append,
        )

        print("\n💡 Next steps:")
        print(f"   - Run: semantic-search")
        print("   - Or use the MCP server for agentic RAG")

        return 0
    except Exception as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        return 1


def search_main():
    """Main entry point for semantic-search CLI command."""
    parser = argparse.ArgumentParser(
        description="Semantic search through indexed documents"
    )
    parser.add_argument(
        "-k",
        "--top-k",
        type=int,
        default=5,
        help="Number of results to return (default: 5)",
    )
    parser.add_argument(
        "--disable-reranking",
        action="store_true",
        help="Disable cross-encoder reranking (enabled by default)",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default=DEFAULT_COLLECTION_NAME,
        help=f"Collection name (default: {DEFAULT_COLLECTION_NAME})",
    )
    parser.add_argument(
        "--chroma-db-path",
        type=str,
        default=DEFAULT_CHROMA_DB_PATH,
        help=f"Chroma DB path (default: {DEFAULT_CHROMA_DB_PATH})",
    )

    args = parser.parse_args()

    try:
        orchestrator = create_query_orchestrator(
            db_path=args.chroma_db_path, collection_name=args.collection_name
        )
        orchestrator.load()
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        print(f"\n💡 Run 'semantic-index' first to create an index", file=sys.stderr)
        return 1
    except ValueError as e:
        print(f"\n❌ Error: {e}", file=sys.stderr)
        return 1

    metadata = orchestrator._get_search_metadata()

    print("\n🔍 Semantic Search")
    print("=" * 60)
    print(f"Collection: {args.collection_name}")
    print(f"ChromaDB: {args.chroma_db_path}")
    print(f"Chunks: {metadata['num_chunks']}")
    print(f"Reranking: {'disabled' if args.disable_reranking else 'enabled'}")
    if not args.disable_reranking:
        print(f"Reranking model: {metadata.get('reranker_model', 'unknown')}")
    print("=" * 60)
    print("\nEnter your query (or 'quit' to exit):\n")

    # Interactive search loop
    while True:
        try:
            query = input("Query: ").strip()

            if not query or query.lower() in ["quit", "exit", "q"]:
                print("\n👋 Goodbye!")
                break

            # Perform search using orchestrator with reranking settings
            search_result = orchestrator.query(
                query,
                top_k=args.top_k,
                enable_reranking=not args.disable_reranking,
                verbose=True,
            )
            results = search_result["results"]

            # Display results
            print()
            if search_result["reranking_used"]:
                print(f"🔄 Reranked results returned: {len(results)}")
            print(orchestrator.format_results(query, results))
            print()

        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n", file=sys.stderr)

    return 0


def api_main():
    """Main entry point for semantic-api CLI command."""
    parser = argparse.ArgumentParser(
        description="Start REST API server for semantic search"
    )
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind (default: 8000)",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default=DEFAULT_COLLECTION_NAME,
        help=f"Collection name (default: {DEFAULT_COLLECTION_NAME})",
    )
    parser.add_argument(
        "--chroma-db-path",
        type=str,
        default=DEFAULT_CHROMA_DB_PATH,
        help=f"Chroma DB path (default: {DEFAULT_CHROMA_DB_PATH})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes (default: 1)",
    )
    parser.add_argument(
        "--enable-cors",
        action="store_true",
        help="Enable CORS middleware",
    )

    args = parser.parse_args()

    try:
        import uvicorn

        from semantic_search.rest_api import create_app

        app = create_app(
            collection_name=args.collection_name,
            chroma_db_path=args.chroma_db_path,
            enable_cors=args.enable_cors,
        )

        print(f"\n🚀 Starting REST API server on {args.host}:{args.port}")
        print(f"   Collection: {args.collection_name}")
        print(f"   ChromaDB: {args.chroma_db_path}")
        print(f"   Workers: {args.workers}")
        print(f"   Docs: http://{args.host}:{args.port}/docs\n")

        uvicorn.run(app, host=args.host, port=args.port, workers=args.workers)
        return 0

    except ImportError:
        print(
            "❌ Error: FastAPI dependencies not installed",
            file=sys.stderr,
        )
        print(
            '💡 Install with: uv pip install -e ".[api]"',
            file=sys.stderr,
        )
        return 1
    except Exception as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    # For testing
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "search":
        sys.exit(search_main())
    else:
        sys.exit(index_main())
