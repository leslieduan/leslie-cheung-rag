# REST API Documentation

## Overview

The Leslie RAG REST API provides HTTP endpoints for semantic search over the Leslie Cheung knowledge base. It uses FastAPI and supports interactive documentation.

## Quick Start

### Installation

```bash
# Install API dependencies
uv pip install -e ".[api]"
```

### Starting the Server

```bash
# Basic usage
semantic-api

# Custom configuration
semantic-api --port 8000 --workers 4 --enable-cors

# With custom collection
semantic-api --collection-name my_collection --chroma-db-path /path/to/chroma
```

### Available Options

| Option | Default | Description |
|--------|---------|-------------|
| `--host` | `0.0.0.0` | Host to bind to |
| `--port` | `8000` | Port to bind to |
| `--collection-name` | `leslie_knowledge` | ChromaDB collection name |
| `--chroma-db-path` | `.chroma` | Path to ChromaDB directory |
| `--workers` | `1` | Number of worker processes |
| `--enable-cors` | `false` | Enable CORS middleware |

## Interactive Documentation

Once the server is running, visit:

- **Swagger UI**: `http://localhost:8000/docs` - Interactive API testing
- **ReDoc**: `http://localhost:8000/redoc` - Clean API reference

## Endpoints

### Health Check

**GET** `/health`

Check server health and get collection statistics.

**Response** (200):
```json
{
  "status": "ok",
  "collection_name": "leslie_knowledge",
  "num_chunks": 328,
  "model": "BAAI/bge-large-en-v1.5",
  "reranker_model": "cross-encoder/ms-marco-MiniLM-L-12-v2"
}
```

**Example**:
```bash
curl http://localhost:8000/health
```

---

### Search

**POST** `/search`

Search the knowledge base using semantic similarity.

**Request Body**:
```json
{
  "query": "Who is Leslie Cheung?",
  "top_k": 5,
  "enable_reranking": true
}
```

**Parameters**:
- `query` (string, required): Natural language search query
- `top_k` (integer, optional): Number of results to return (1-100, default: 5)
- `enable_reranking` (boolean, optional): Use cross-encoder reranking (default: true)

**Response** (200):
```json
{
  "query": "Who is Leslie Cheung?",
  "results": [
    {
      "content": "Leslie Cheung Kwok-wing (born Cheung Fat-chung; 12 September 1956...",
      "score": 8.71,
      "metadata": {
        "chunk_index": 0,
        "source_file": "Leslie_Cheung_wiki_cleaned.md",
        "source_type": "wikipedia",
        "chapter": "Introduction",
        "word_count": 323
      }
    }
  ],
  "total_results": 5,
  "reranking_used": true,
  "metadata": {
    "collection_name": "leslie_knowledge",
    "num_chunks": 328,
    "model": "BAAI/bge-large-en-v1.5",
    "reranker_model": "cross-encoder/ms-marco-MiniLM-L-12-v2"
  }
}
```

**Score Interpretation**:
- **Without reranking**: Cosine similarity scores (0-1, higher = more similar)
- **With reranking**: Cross-encoder logits (-10 to +10, higher = more relevant)
  - Scores are relative rankings within the same query
  - Negative scores are normal and indicate lower relevance
  - Don't compare scores across different queries

**Example**:
```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What movies did Leslie Cheung act in?",
    "top_k": 5,
    "enable_reranking": true
  }'
```

---

## Error Responses

### 400 Bad Request
Invalid request parameters.

```json
{
  "detail": "Invalid request: query cannot be empty"
}
```

### 404 Not Found
Collection or database not found.

```json
{
  "detail": "Collection not found: Collection 'nonexistent' does not exist"
}
```

### 422 Validation Error
Pydantic validation failed (e.g., invalid types, out of range).

```json
{
  "detail": [
    {
      "loc": ["body", "top_k"],
      "msg": "ensure this value is greater than or equal to 1",
      "type": "value_error.number.not_ge"
    }
  ]
}
```

### 500 Internal Server Error
Server error during processing.

```json
{
  "detail": "Server error: Orchestrator not loaded"
}
```

---

## Usage Examples

### Python Client

```python
import requests

# Initialize client
base_url = "http://localhost:8000"

# Health check
health = requests.get(f"{base_url}/health").json()
print(f"Collection: {health['collection_name']}")
print(f"Chunks: {health['num_chunks']}")

# Search
response = requests.post(
    f"{base_url}/search",
    json={
        "query": "What are Leslie Cheung's achievements?",
        "top_k": 5,
        "enable_reranking": True
    }
)

results = response.json()
print(f"Query: {results['query']}")
print(f"Found {results['total_results']} results")
print(f"Reranking: {results['reranking_used']}")

for idx, result in enumerate(results['results'], 1):
    print(f"\n[{idx}] Score: {result['score']:.3f}")
    print(f"Source: {result['metadata']['source_file']}")
    print(f"Content: {result['content'][:200]}...")
```

### JavaScript Client

```javascript
// Health check
const health = await fetch('http://localhost:8000/health');
const healthData = await health.json();
console.log(`Collection: ${healthData.collection_name}`);

// Search
const response = await fetch('http://localhost:8000/search', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    query: 'Leslie Cheung movies',
    top_k: 5,
    enable_reranking: true
  })
});

const data = await response.json();
data.results.forEach((result, idx) => {
  console.log(`[${idx + 1}] ${result.score.toFixed(3)}: ${result.content.substring(0, 100)}...`);
});
```

### cURL Examples

```bash
# Health check
curl http://localhost:8000/health

# Basic search
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Leslie Cheung biography"}'

# Search with custom parameters
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Leslie Cheung film career",
    "top_k": 10,
    "enable_reranking": false
  }'

# Pretty-print JSON response
curl -s http://localhost:8000/health | python -m json.tool
```

---

## Architecture

### Components

```
src/semantic_search/rest_api/
├── main.py              # FastAPI app factory
├── dependencies.py      # Shared dependencies (lazy loading)
├── schemas/
│   ├── requests.py      # Request models
│   └── responses.py     # Response models
└── routers/
    ├── health.py        # Health endpoint
    └── search.py        # Search endpoint
```

### Lazy Loading

The orchestrator (embedding model + reranker) is loaded **on first request** rather than at startup. This:
- Reduces server startup time
- Avoids timeouts during initialization
- Matches the MCP server pattern

### Concurrency

The API uses synchronous orchestrator calls in async endpoints:
- For I/O-bound concurrency, use multiple workers: `--workers 4`
- Each worker handles requests independently
- The orchestrator is CPU-bound, so threading provides minimal benefit

---

## Production Deployment

### Using Uvicorn Directly

```bash
uvicorn semantic_search.rest_api.main:create_app \
  --host 0.0.0.0 \
  --port 8000 \
  --workers 4
```

### Docker

```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY . .

RUN pip install -e ".[api]"

EXPOSE 8000
CMD ["semantic-api", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

### Environment Variables

While the current implementation uses CLI arguments, you can set defaults:

```bash
export COLLECTION_NAME=my_collection
export CHROMA_DB_PATH=/data/chroma
semantic-api --collection-name "$COLLECTION_NAME" --chroma-db-path "$CHROMA_DB_PATH"
```

---

## Performance Considerations

### Response Times

- **First request**: 2-5s (lazy loading of models)
- **Subsequent requests**:
  - Without reranking: 100-300ms
  - With reranking: 300-800ms

### Optimization Tips

1. **Use multiple workers** for concurrent requests:
   ```bash
   semantic-api --workers 4
   ```

2. **Disable reranking** for faster responses (lower quality):
   ```json
   {"query": "...", "enable_reranking": false}
   ```

3. **Reduce top_k** for faster processing:
   ```json
   {"query": "...", "top_k": 3}
   ```

4. **Enable CORS only if needed** (adds overhead):
   ```bash
   semantic-api --enable-cors
   ```

---

## Troubleshooting

### Server won't start

**Error**: `Collection not found`
- **Solution**: Run `semantic-index` first to create the collection

**Error**: `Address already in use`
- **Solution**: Change port with `--port 8001` or kill the process:
  ```bash
  lsof -ti:8000 | xargs kill -9
  ```

### Import errors

**Error**: `ModuleNotFoundError: No module named 'fastapi'`
- **Solution**: Install API dependencies:
  ```bash
  uv pip install -e ".[api]"
  ```

### Slow responses

- First request is slow (model loading) - this is expected
- Increase workers for concurrent load
- Consider disabling reranking for speed
- Check ChromaDB path is correct and accessible

---

## API Versioning

Current version: `0.1.0`

Version is included in:
- FastAPI app metadata
- `/health` endpoint response (future)
- OpenAPI schema

---

## Future Enhancements

Not yet implemented (see `docs/PLAN.md`):

- [ ] Authentication (API keys)
- [ ] Rate limiting
- [ ] Batch search endpoint
- [ ] Collection management endpoints (CRUD)
- [ ] Filtering by metadata
- [ ] Environment variable configuration
- [ ] Prometheus metrics
- [ ] WebSocket support for streaming
- [ ] Caching layer (Redis)

---

## See Also

- [Main README](../README.md) - Project overview
- [PLAN.md](PLAN.md) - Full roadmap and future features
- [Interactive Swagger Docs](http://localhost:8000/docs) - When server is running
- [MCP Server](../src/semantic_search/interfaces/mcp_server.py) - Alternative interface
