"""FastAPI application factory."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from semantic_search.constants import DEFAULT_CHROMA_DB_PATH, DEFAULT_COLLECTION_NAME
from semantic_search.rest_api.dependencies import set_config
from semantic_search.rest_api.routers import health, search


def create_app(
    collection_name: str = DEFAULT_COLLECTION_NAME,
    chroma_db_path: str = DEFAULT_CHROMA_DB_PATH,
    enable_cors: bool = False,
) -> FastAPI:
    """
    Create and configure FastAPI application.

    Args:
        collection_name: ChromaDB collection name
        chroma_db_path: Path to ChromaDB directory
        enable_cors: Enable CORS middleware

    Returns:
        Configured FastAPI application
    """
    # Set global configuration
    set_config(collection_name, chroma_db_path)

    # Create app, fast-api can auto generate docs using swagger ui (good for Interactive testing and development) and reddoc (good for Clean documentation and reference)
    app = FastAPI(
        title="Leslie RAG API",
        description="Semantic search API for Leslie Cheung knowledge base",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Optional CORS
    if enable_cors:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    # Include routers
    app.include_router(health.router, tags=["Health"])
    app.include_router(search.router, tags=["Search"])

    return app
