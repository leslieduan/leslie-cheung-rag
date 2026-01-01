# How to Create a RAG System

**RAG** (Retrieval-Augmented Generation) = Semantic Search + LLM

## Architecture Overview

```
User Query
    ↓
1. Embed Query
    ↓
2. Search Similar Documents (Vector DB)
    ↓
3. Retrieve Top-K Documents
    ↓
4. Pass to LLM with Context
    ↓
Generated Answer
```

## Step-by-Step Implementation

### 1. Embed and Store Documents

Use `SentenceTransformer` to embed all your documents once:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(documents, normalize_embeddings=True)
```

Store embeddings in a vector database:
- **Postgres + pgvector**: Best for structured data with metadata
- **FAISS**: Fast, in-memory, good for prototypes
- **ChromaDB**: Easy to use, built for LLM apps
- **Pinecone**: Managed cloud solution

Example with pgvector:
```sql
CREATE EXTENSION vector;

CREATE TABLE documents (
    id SERIAL PRIMARY KEY,
    content TEXT,
    embedding VECTOR(384),  -- all-MiniLM-L6-v2 dimension
    metadata JSONB
);

-- Build ANN index for fast search
CREATE INDEX ON documents USING ivfflat (embedding vector_cosine_ops);
```

### 2. Handle User Query

When a query comes in, embed it using the same model:

```python
query = "How do I fix a car battery?"
query_embedding = model.encode(query, normalize_embeddings=True)
```

### 3. Retrieve Relevant Documents

Perform nearest neighbor search in vector database:

```sql
SELECT content, metadata, 1 - (embedding <=> $query_embedding) AS similarity
FROM documents
ORDER BY embedding <=> $query_embedding
LIMIT 5;
```

Or with FAISS:
```python
import faiss

index = faiss.IndexFlatIP(384)  # Inner product (for normalized vectors)
index.add(embeddings)

distances, indices = index.search(query_embedding, k=5)
retrieved_docs = [documents[i] for i in indices[0]]
```

### 4. Generate Answer with LLM

Pass the query and retrieved documents to your LLM:

```python
context = "\n\n".join(retrieved_docs)

prompt = f"""Based on the following documents, answer the question.

Documents:
{context}

Question: {query}

Answer:"""

# Use OpenAI, Anthropic, or local LLM
response = llm.generate(prompt)
```

**Example with Anthropic Claude:**
```python
import anthropic

client = anthropic.Anthropic(api_key="your-key")

message = client.messages.create(
    model="claude-sonnet-4.5",
    max_tokens=1024,
    messages=[{
        "role": "user",
        "content": prompt
    }]
)

answer = message.content[0].text
```

## RAG Pipeline Complete! 🎉

### Flow Summary

1. **Offline (once)**:
   - Embed all documents
   - Store in vector database
   - Build ANN index

2. **Online (per query)**:
   - Embed user query (~2ms)
   - Vector search (~10ms)
   - LLM generation (~2-5s)

## Advanced Techniques

### Metadata Filtering

Store structured metadata alongside embeddings for powerful filtering:

```python
documents = [
    {
        "content": "Python tutorial for beginners",
        "metadata": {
            "category": "programming",
            "language": "python",
            "difficulty": "beginner",
            "publish_date": "2024-01-15",
            "author": "John Doe"
        }
    }
]
```

**Use cases:**

1. **Pre-filtering** - Filter before vector search (faster)
2. **Post-filtering** - Filter after vector search (more flexible)
3. **Hybrid filtering** - Combine both approaches

**Examples:**

```python
# pgvector with metadata filtering
query = """
SELECT content, metadata,
       1 - (embedding <=> $query_embedding) AS similarity
FROM documents
WHERE metadata->>'category' = 'programming'
  AND metadata->>'difficulty' = 'beginner'
  AND (metadata->>'publish_date')::date > '2024-01-01'
ORDER BY embedding <=> $query_embedding
LIMIT 5;
```

```python
# ChromaDB with metadata filtering
collection.query(
    query_embeddings=query_embedding,
    n_results=5,
    where={
        "$and": [
            {"category": "programming"},
            {"difficulty": "beginner"},
            {"publish_date": {"$gte": "2024-01-01"}}
        ]
    }
)
```

**Benefits:**
- ✅ Improve precision (only search relevant subset)
- ✅ Reduce latency (smaller search space)
- ✅ Enable business logic (access control, time-based filters)
- ✅ Support multi-tenancy (filter by user_id, org_id)

### Hybrid Search

Combine semantic + keyword search for best results:

```python
# Semantic score
semantic_score = cosine_similarity(query_emb, doc_emb)

# Keyword score (BM25)
keyword_score = bm25_score(query, document)

# Combined score
final_score = 0.7 * semantic_score + 0.3 * keyword_score
```

**Why hybrid?**
- Semantic search: Good for conceptual matches ("car won't start" → "battery dead")
- Keyword search: Good for exact matches (product names, codes, IDs)
- Combined: Best of both worlds

**Implementation with pgvector:**

```sql
-- Full-text search + vector search
SELECT content,
       ts_rank(to_tsvector('english', content), query) AS keyword_score,
       1 - (embedding <=> $query_embedding) AS semantic_score,
       (0.3 * ts_rank(to_tsvector('english', content), query) +
        0.7 * (1 - (embedding <=> $query_embedding))) AS final_score
FROM documents,
     plainto_tsquery('english', $query_text) query
WHERE to_tsvector('english', content) @@ query
   OR embedding <=> $query_embedding < 0.5
ORDER BY final_score DESC
LIMIT 5;
```

### Query Expansion
Use LLM to rephrase query:
```python
expanded_query = llm.generate(f"Rephrase this query 3 ways: {query}")
# Search with all variations
```

### Re-ranking
Use cross-encoder to re-rank top results:
```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
scores = reranker.predict([(query, doc) for doc in top_docs])
```

### Citation
Track which documents were used:
```python
answer = f"{generated_text}\n\nSources:\n"
for i, doc in enumerate(retrieved_docs):
    answer += f"[{i+1}] {doc['title']}\n"
```

## Orchestration / Query Layer

The orchestration layer is the "glue" that connects all RAG components into a cohesive application.

### What It Does

1. **Query Understanding**
   - Parse user intent
   - Detect query type (factual, conversational, analytical)
   - Extract filters from natural language

2. **Routing**
   - Choose retrieval strategy (vector, keyword, hybrid)
   - Select appropriate data sources
   - Determine number of results needed

3. **Execution**
   - Coordinate vector search, metadata filtering, re-ranking
   - Handle errors and fallbacks
   - Manage caching and rate limits

4. **Post-Processing**
   - Format results for LLM
   - Add citations and metadata
   - Apply business logic

### Architecture

```
User Query
    ↓
┌─────────────────────────────────────┐
│   Orchestration Layer (Query API)   │
├─────────────────────────────────────┤
│                                     │
│  1. Parse Query                     │
│  2. Extract Filters                 │
│  3. Choose Strategy                 │
│     ├─ Vector Search                │
│     ├─ Keyword Search               │
│     ├─ Hybrid Search                │
│     └─ Metadata Filtering           │
│  4. Execute Retrieval               │
│  5. Re-rank Results                 │
│  6. Format for LLM                  │
│                                     │
└─────────────────────────────────────┘
    ↓
LLM Generation
```

### Example Implementation

```python
class RAGOrchestrator:
    def __init__(self, vector_db, llm, reranker=None):
        self.vector_db = vector_db
        self.llm = llm
        self.reranker = reranker

    def query(self, user_query: str, filters: dict = None) -> dict:
        """Main orchestration method"""

        # 1. Analyze query
        query_type = self._classify_query(user_query)

        # 2. Extract metadata filters from natural language
        if not filters:
            filters = self._extract_filters(user_query)

        # 3. Choose retrieval strategy
        if query_type == "exact_match":
            results = self._keyword_search(user_query, filters)
        elif query_type == "conceptual":
            results = self._vector_search(user_query, filters)
        else:
            results = self._hybrid_search(user_query, filters)

        # 4. Re-rank if available
        if self.reranker and len(results) > 5:
            results = self._rerank(user_query, results)

        # 5. Format context for LLM
        context = self._format_context(results)

        # 6. Generate answer
        answer = self._generate_answer(user_query, context)

        return {
            "answer": answer,
            "sources": [r["metadata"] for r in results],
            "query_type": query_type,
            "filters_applied": filters
        }

    def _classify_query(self, query: str) -> str:
        """Determine query type using simple heuristics or LLM"""
        # Use LLM for better classification
        prompt = f"Classify this query as 'exact_match', 'conceptual', or 'hybrid': {query}"
        return self.llm.generate(prompt, max_tokens=20).strip().lower()

    def _extract_filters(self, query: str) -> dict:
        """Extract metadata filters from natural language"""
        # Example: "Python tutorials from 2024" → {"language": "python", "year": "2024"}
        prompt = f"""Extract metadata filters from this query as JSON.
Query: {query}
Output only valid JSON with keys like: category, language, date_range, author, etc.
If no filters, return {{}}.
"""
        response = self.llm.generate(prompt, max_tokens=100)
        return json.loads(response)

    def _vector_search(self, query: str, filters: dict) -> list:
        """Semantic vector search with metadata filtering"""
        query_embedding = self.embed(query)
        return self.vector_db.search(
            embedding=query_embedding,
            filters=filters,
            top_k=10
        )

    def _keyword_search(self, query: str, filters: dict) -> list:
        """BM25 keyword search"""
        return self.vector_db.keyword_search(
            query=query,
            filters=filters,
            top_k=10
        )

    def _hybrid_search(self, query: str, filters: dict) -> list:
        """Combine vector + keyword search"""
        vector_results = self._vector_search(query, filters)
        keyword_results = self._keyword_search(query, filters)

        # Merge and re-score
        return self._merge_results(vector_results, keyword_results)

    def _rerank(self, query: str, results: list) -> list:
        """Re-rank using cross-encoder"""
        pairs = [(query, r["content"]) for r in results]
        scores = self.reranker.predict(pairs)

        # Sort by new scores
        ranked = sorted(zip(results, scores), key=lambda x: x[1], reverse=True)
        return [r for r, _ in ranked]

    def _format_context(self, results: list) -> str:
        """Format retrieved docs for LLM"""
        context = ""
        for i, result in enumerate(results[:5]):
            context += f"\n[Document {i+1}]\n"
            context += f"Title: {result['metadata'].get('title', 'Unknown')}\n"
            context += f"Content: {result['content']}\n"
        return context

    def _generate_answer(self, query: str, context: str) -> str:
        """Generate final answer using LLM"""
        prompt = f"""Based on the documents below, answer the question.
Cite sources using [Document N] format.

{context}

Question: {query}
Answer:"""
        return self.llm.generate(prompt, max_tokens=500)
```

### Usage

```python
# Initialize orchestrator
orchestrator = RAGOrchestrator(
    vector_db=chromadb_client,
    llm=claude_client,
    reranker=cross_encoder
)

# Simple query
result = orchestrator.query("How do I deploy a Python app?")

# Query with explicit filters
result = orchestrator.query(
    "Show me Python tutorials",
    filters={"language": "python", "difficulty": "beginner"}
)

print(result["answer"])
print(f"Sources: {result['sources']}")
print(f"Query type: {result['query_type']}")
```

### Advanced Features

**1. Query Routing with Multiple Indexes**

```python
class MultiIndexOrchestrator(RAGOrchestrator):
    def __init__(self, indexes: dict, llm):
        self.indexes = indexes  # {"docs": db1, "code": db2, "wiki": db3}
        self.llm = llm

    def query(self, user_query: str):
        # Route to appropriate index
        index_name = self._route_to_index(user_query)
        self.vector_db = self.indexes[index_name]

        return super().query(user_query)

    def _route_to_index(self, query: str) -> str:
        """Determine which index to use"""
        prompt = f"Which knowledge base should handle this query? Options: docs, code, wiki. Query: {query}"
        return self.llm.generate(prompt, max_tokens=10).strip().lower()
```

**2. Conversation Memory**

```python
class ConversationalOrchestrator(RAGOrchestrator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.conversation_history = []

    def query(self, user_query: str):
        # Add conversation context
        contextualized_query = self._add_conversation_context(user_query)

        result = super().query(contextualized_query)

        # Store in history
        self.conversation_history.append({
            "query": user_query,
            "answer": result["answer"]
        })

        return result

    def _add_conversation_context(self, query: str) -> str:
        """Rewrite query with conversation context"""
        if not self.conversation_history:
            return query

        recent = self.conversation_history[-3:]  # Last 3 turns
        context = "\n".join([f"Q: {h['query']}\nA: {h['answer']}" for h in recent])

        prompt = f"""Given this conversation history:
{context}

Rewrite this follow-up question as a standalone question:
{query}

Standalone question:"""

        return self.llm.generate(prompt, max_tokens=100)
```

**3. Caching and Rate Limiting**

```python
from functools import lru_cache
import hashlib

class CachedOrchestrator(RAGOrchestrator):
    @lru_cache(maxsize=1000)
    def _cached_search(self, query_hash: str, filters_hash: str):
        """Cache search results"""
        return self._vector_search(query_hash, json.loads(filters_hash))

    def query(self, user_query: str, filters: dict = None):
        # Create cache keys
        query_hash = hashlib.md5(user_query.encode()).hexdigest()
        filters_hash = json.dumps(filters or {}, sort_keys=True)

        # Use cached results
        results = self._cached_search(query_hash, filters_hash)

        # Rest of pipeline...
        return super().query(user_query, filters)
```

### Why Orchestration Matters

Without orchestration:
```python
# Scattered logic in application code
results = vector_db.search(query)
if not results:
    results = keyword_search(query)
if user_filter:
    results = filter_results(results, user_filter)
formatted = format_for_llm(results)
answer = llm.generate(formatted)
```

With orchestration:
```python
# Clean, maintainable API
result = orchestrator.query(query, filters=user_filters)
```

**Benefits:**
- ✅ Single entry point for RAG queries
- ✅ Centralized business logic
- ✅ Easy to test and debug
- ✅ Reusable across applications
- ✅ Easy to add features (caching, logging, monitoring)

## Resources

- [pgvector GitHub](https://github.com/pgvector/pgvector)
- [FAISS Documentation](https://faiss.ai/)
- [ChromaDB](https://www.trychroma.com/)
- [Anthropic Claude API](https://docs.anthropic.com/)
- [OpenAI API](https://platform.openai.com/docs)
