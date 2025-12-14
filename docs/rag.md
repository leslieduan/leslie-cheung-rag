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

### Hybrid Search
Combine semantic + keyword search:
```python
# Semantic score
semantic_score = cosine_similarity(query_emb, doc_emb)

# Keyword score (BM25)
keyword_score = bm25_score(query, document)

# Combined score
final_score = 0.7 * semantic_score + 0.3 * keyword_score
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

## Resources

- [pgvector GitHub](https://github.com/pgvector/pgvector)
- [FAISS Documentation](https://faiss.ai/)
- [ChromaDB](https://www.trychroma.com/)
- [Anthropic Claude API](https://docs.anthropic.com/)
- [OpenAI API](https://platform.openai.com/docs)
