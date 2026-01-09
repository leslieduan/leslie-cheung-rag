"""Response models for REST API."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SearchResult(BaseModel):
    """Single search result."""

    content: str = Field(..., description="Document chunk content")
    score: float = Field(..., description="Relevance score")
    metadata: Dict[str, Any] = Field(..., description="Chunk metadata")


class SearchResponse(BaseModel):
    """Response model for search endpoint."""

    query: str
    results: List[SearchResult]
    total_results: int
    reranking_used: bool
    metadata: Dict[str, Any]


class HealthResponse(BaseModel):
    """Response model for health check."""

    status: str
    collection_name: str
    num_chunks: int
    model: str
    reranker_model: Optional[str] = None
