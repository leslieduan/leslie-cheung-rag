"""Request models for REST API."""

from typing import Literal

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Request model for search endpoint."""

    query: str = Field(..., description="Natural language query", min_length=1)
    top_k: int = Field(5, description="Number of results to return", ge=1, le=100)
    enable_reranking: bool = Field(True, description="Enable cross-encoder reranking")
    search_mode: Literal["semantic", "keyword", "hybrid"] = Field(
        "semantic",
        description="Search mode: semantic (embedding), keyword (BM25), or hybrid (both)",
    )
