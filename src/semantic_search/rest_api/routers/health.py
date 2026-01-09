"""Health check endpoint."""

from fastapi import APIRouter, HTTPException

from semantic_search.rest_api.dependencies import get_orchestrator
from semantic_search.rest_api.schemas.responses import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint with collection statistics."""
    try:
        orch = get_orchestrator()
        metadata = orch._get_search_metadata()

        return HealthResponse(
            status="ok",
            collection_name=metadata["collection_name"],
            num_chunks=metadata["num_chunks"],
            model=metadata["model"],
            reranker_model=metadata.get("reranker_model"),
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Collection not found: {str(e)}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid configuration: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")
