"""Shared dependencies for API endpoints."""

import sys
from typing import Any, Dict

from semantic_search.core.orchestrator import create_query_orchestrator

# Global state (lazy loaded)
orchestrator = None
config: Dict[str, Any] = {}


def get_orchestrator():
    """
    Get or initialize the orchestrator (lazy loading).

    This dependency is called by endpoints to ensure orchestrator is loaded.
    First call loads the orchestrator, subsequent calls return cached instance.
    """
    global orchestrator

    if orchestrator is None:
        print("Loading orchestrator on first request...", file=sys.stderr)
        orchestrator = create_query_orchestrator(
            db_path=config["chroma_db_path"],
            collection_name=config["collection_name"],
        )
        orchestrator.load(verbose=False)
        print("✓ Orchestrator loaded", file=sys.stderr)

    return orchestrator


def set_config(collection_name: str, chroma_db_path: str):
    """Set global configuration for API."""
    global config
    config = {
        "collection_name": collection_name,
        "chroma_db_path": chroma_db_path,
    }
