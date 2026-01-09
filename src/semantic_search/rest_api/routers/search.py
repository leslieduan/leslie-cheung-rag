"""Search endpoint."""

from fastapi import APIRouter, HTTPException

from semantic_search.rest_api.dependencies import get_orchestrator
from semantic_search.rest_api.schemas import SearchRequest, SearchResponse, SearchResult

router = APIRouter()


@router.post("/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """
    Search the knowledge base using semantic similarity.

    Returns results ranked by relevance, optionally reranked using cross-encoder.
    """
    try:
        orch = get_orchestrator()

        # Execute search
        result = orch.query(
            user_query=request.query,
            top_k=request.top_k,
            strategy=request.search_mode,
            enable_reranking=request.enable_reranking,
            verbose=False,
        )

        # Format results
        formatted_results = [
            SearchResult(
                content=chunk["content"],
                score=score,
                metadata=chunk["metadata"],
            )
            for chunk, score in result["results"]
        ]

        return SearchResponse(
            query=result["query"],
            results=formatted_results,
            total_results=len(formatted_results),
            reranking_used=result["reranking_used"],
            metadata=result["metadata"],
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=f"Collection not found: {str(e)}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid request: {str(e)}")
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {str(e)}")
