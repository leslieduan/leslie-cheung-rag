# Personal Semantic Search Engine

**Goal**: Build a semantic search system for personal knowledge base (notes, READMEs, blog posts) using embeddings, with eventual RAG capabilities.

---

## Technical Stack

- **Model**: `sentence-transformers/all-MiniLM-L6-v2`
  - 384-dimensional embeddings
  - Fast inference, good quality
  - Supports CPU and MPS (Apple Silicon GPU)
- **Libraries**:
  - `sentence-transformers` - High-level model interface
  - `transformers` - Low-level model access
  - `torch` - PyTorch backend
- **Similarity**: Cosine similarity
- **Storage**: Currently using pickle (demo), planning vector database for production

---

## Progress Tracking

### Done

- [x] Set up model loading (`main.py`)
- [x] Understand mean pooling for sentence embeddings
- [x] Create device benchmark (CPU vs MPS) (`benchmark.py`)
- [x] Refactor benchmark to use functions
- [x] Set up `.gitignore`
- [x] Implement cosine similarity search
- [x] Implement top-k retrieval
- [x] Add embeddings caching (pickle)
- [x] Refactor to use dataclass for parameters
- [x] Add type hints and documentation
- [x] Set up pre-commit hooks (black, isort, gitlint)
- [x] Create project documentation
- [x] Document chunking implementation (`chunker.py`)
- [x] File indexing system (`index_documents.py`)
- [x] Chunk-based semantic search (`search.py`)
- [x] Update MCP server for chunked documents
- [x] Test with Alice in Wonderland (~30k words → 660 chunks)
- [x] Optimize chunking (400 word targets, chapter detection, smart overlap)
- [x] Improved indexing (66 chunks, 465 words avg, 12 chapters detected)

### In Progress

- [ ] Multi-file indexing

### Todo

- [ ] Add context window retrieval (return neighboring chunks)
- [ ] Vector database integration (FAISS/ChromaDB)
- [x] Traditional RAG integration with LLM
- [x] Test MCP server with Claude Desktop

---

## Implementation Steps

### Phase 1: Data Indexing

1. **File reading**

   - Scan directories for target files (.md, .txt, .py, etc.)
   - Read and chunk documents (handle long documents)
   - Store metadata (filename, path, timestamp)

2. **Generate embeddings**

   - Encode all documents/chunks using the model
   - Batch processing for efficiency
   - Progress tracking for large datasets

3. **Storage**
   - Save embeddings with metadata
   - Options:
     - Simple: numpy arrays + pickle
     - Scalable: FAISS, ChromaDB, or Pinecone
     - SQLite for metadata + numpy for vectors

### Phase 2: Search & Retrieval

1. **Query processing**

   - Encode user query into embedding
   - Normalize vectors

2. **Similarity search**

   - Compute cosine similarity between query and all documents
   - Formula: `similarity = (A · B) / (||A|| × ||B||)`
   - Efficient with normalized vectors: just dot product

3. **Top-k retrieval**

   - Sort by similarity score
   - Return top k results (k=5 or 10)
   - Include metadata and relevance scores

4. **Display results**
   - Show filename, snippet, and score
   - Optionally show context around matches

### Phase 3: Traditional RAG Integration

1. **Context preparation**

   - Take top-k search results
   - Format as context for LLM prompt

2. **LLM integration**

   - Options: OpenAI API, Anthropic Claude, local models
   - Prompt template: "Based on these documents: {context}\n\nAnswer: {query}"

3. **Response generation**
   - Send query + context to LLM
   - Stream or return complete response
   - Cite sources from retrieved documents

### Phase 4: Agentic RAG with MCP (Advanced)

1. **MCP Server Implementation**

   - Create MCP server exposing semantic search as a tool
   - LLM can actively call the search function
   - LLM decides what queries to make and when

2. **Tool Definition**

   - `semantic_search` tool with parameters (query, top_k)
   - Returns documents with scores
   - LLM can call multiple times to gather information

3. **Benefits**
   - LLM has agency over retrieval process
   - Can refine queries based on initial results
   - Can search multiple times until satisfied
   - More intelligent and context-aware retrieval

---

## Data Sources to Index

### Personal Knowledge

- Your notes (Markdown, text files)
- Code README files
- Documentation you've written

### External Content

- Blog posts (saved as markdown)
- Technical articles
- Code comments/docstrings

### Future Expansions

- Emails
- PDFs (requires PDF parsing)
- Web pages (requires scraping)
- Code repositories (semantic code search)

---

## Performance Considerations

- **Device selection**: Benchmark showed MPS (GPU) vs CPU performance
- **Batch size**: Optimize for throughput (tested with 128)
- **Caching**: Store embeddings to avoid re-encoding unchanged documents
- **Incremental updates**: Only re-index new/modified files

---

## Future Enhancements

- **Hybrid search**: Combine semantic + keyword search (BM25)
- **Filters**: Search by date, file type, directory
- **Query expansion**: Use LLM to rephrase queries
- **Clustering**: Group similar documents
- **Web UI**: Build a simple search interface
- **Monitoring**: Track search quality and usage patterns
