# Cosine Similarity Notes

## Definition

两个向量的余弦相似度（cosine similarity）是衡量它们方向相似程度的指标，值域为 [-1, 1]。

计算公式为：

```python
cos θ = (a · b) / (||a|| · ||b||)
```

其中：

- `a · b` 是向量点积（dot product）
- `||a||` 和 `||b||` 是向量的范数（norm/magnitude）

Interpretation:

- **1.0**: 完全相同方向（完全相似）
- **0.0**: 正交（无相关性）
- **-1.0**: 完全相反方向（完全不同）

语义搜索中通常值在 0.3 到 0.95 之间。

## Implementation Methods

### 1. NumPy（最基础、手动计算）

```python
import numpy as np

# 示例向量
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

# 计算点积
dot_product = np.dot(a, b)
# np.dot(a,b) = a · b = ||a|| ||b|| cos θ

# 计算范数
norm_a = np.linalg.norm(a)
norm_b = np.linalg.norm(b)

# 余弦相似度
cosine_similarity = dot_product / (norm_a * norm_b)
```

### 2. PyTorch（适用于 GPU 和深度学习）

```python
import torch
from torch.nn.functional import cosine_similarity

a = torch.tensor([1., 2., 3.])
b = torch.tensor([4., 5., 6.])

# 需要添加维度（unsqueeze）以匹配函数要求
sim = cosine_similarity(a.unsqueeze(0), b.unsqueeze(0))
```

## L2 Normalization

### Definition

L2 归一化（L2 normalization）是将向量缩放到单位长度的过程，使其 L2 范数为 1。

**公式：**

```python
normalized_vector = vector / ||vector||₂
```

其中 `||vector||₂` 是向量的 L2 范数（欧几里得长度）：

```python
||a||₂ = sqrt(a₁² + a₂² + ... + aₙ²)
```

### Example

```python
import numpy as np

# 原始向量
a = np.array([3, 4])
print(f"Original: {a}")
print(f"L2 norm: {np.linalg.norm(a)}")  # sqrt(3² + 4²) = 5

# L2 归一化
a_normalized = a / np.linalg.norm(a)
print(f"Normalized: {a_normalized}")  # [0.6, 0.8]
print(f"L2 norm after: {np.linalg.norm(a_normalized)}")  # 1.0
```

**验证：**

```python
sqrt(0.6² + 0.8²) = sqrt(0.36 + 0.64) = sqrt(1.0) = 1.0 ✓
```

### Why L2 Normalization for Similarity?

归一化后的向量有一个重要性质：**余弦相似度等于点积**

**未归一化时：**

```python
cosine_similarity(a, b) = (a · b) / (||a|| · ||b||)
```

需要计算两个范数和一个除法。

**归一化后：**

```python
||a||₂ = 1, ||b||₂ = 1
cosine_similarity(a, b) = (a · b) / (1 · 1) = a · b
```

只需计算点积！

---

# Python Import Styles and Editable Installation

## Relative vs Absolute Imports

Python supports two import styles for modules within a package:

### Relative Imports (Using `.` and `..`)

```python
# In file: src/semantic_search/core/orchestrator.py
from ..models.embeddings import EmbeddingProvider  # Go up 1 level, then into models/
from .reranker import Reranker                     # Same level (core/)
```

**How it works:**
- Uses the `__package__` attribute to determine parent package
- `.` means current package
- `..` means parent package
- `...` means grandparent package (and so on)

**Limitations:**
- Only works when Python knows the file is part of a package
- **Fails when running as script:** `python src/semantic_search/interfaces/mcp_server.py`
- **Works when running as module:** `python -m semantic_search.interfaces.mcp_server`

### Absolute Imports (Using Full Package Path)

```python
# In file: src/semantic_search/core/orchestrator.py
from semantic_search.models.embeddings import EmbeddingProvider
from semantic_search.core.reranker import Reranker
```

**How it works:**
- Uses Python's `sys.path` to find the package
- Requires the package to be "findable" by Python
- Package must be installed or its parent directory must be in `sys.path`

**Advantages:**
- ✅ Crystal clear - immediately obvious where imports come from
- ✅ No ambiguity about what `..` or `.` means
- ✅ Works both as script and as module
- ✅ Better IDE support (autocomplete, "Go to Definition", refactoring)
- ✅ Easier to move files around
- ✅ Standard practice in major Python projects (Django, Flask, etc.)

## Why Absolute Imports Fail Without Installation

### The Problem

When you try to use absolute imports without installation:

```bash
python -c "from semantic_search import QueryOrchestrator"
# ❌ ModuleNotFoundError: No module named 'semantic_search'
```

**Why?** Python searches for packages in directories listed in `sys.path`:

```python
import sys
print(sys.path)
# ['/usr/lib/python3.12', '/usr/lib/python3.12/site-packages', ...]
# Notice: /Users/leslie/llms/leslie-rag/src is NOT in the list!
```

Without installation, Python has no idea where to find `semantic_search`.

## Solution: Editable Installation

### What is Editable Mode?

Editable mode (`pip install -e .` or `uv pip install -e .`) creates a link between your development directory and Python's package system.

**Installation command:**

```bash
# Navigate to project root
cd /Users/leslie/llms/leslie-rag

# Install in editable mode with optional dependencies
uv pip install -e ".[mcp]"
```

### What Happens During Installation

1. **Reads `pyproject.toml`:**
   ```toml
   [tool.hatch.build.targets.wheel]
   packages = ["src/semantic_search"]
   ```

2. **Creates a link** in your virtual environment:
   ```
   .venv/lib/python3.12/site-packages/semantic-search.egg-link
   → points to /Users/leslie/llms/leslie-rag/src
   ```

3. **Adds to `sys.path`:**
   ```python
   import sys
   print(sys.path)
   # Now includes: '/Users/leslie/llms/leslie-rag/src'
   ```

4. **Now Python can find it:**
   ```bash
   python -c "from semantic_search import QueryOrchestrator"
   # ✅ Works!
   ```

### Benefits of Editable Mode

1. **No reinstall needed** - Changes to source code are immediately reflected
2. **Works everywhere** - Absolute imports work in all files
3. **IDE support** - IntelliSense, autocomplete, and refactoring work properly
4. **Entry points work** - CLI commands defined in `pyproject.toml` become available:
   ```bash
   semantic-index    # Defined as: semantic_search.interfaces.cli:index_main
   semantic-search   # Defined as: semantic_search.interfaces.cli:search_main
   ```

## The `__package__` Attribute Explained

### Running as Script vs Module

**Script mode (direct execution):**
```bash
python src/semantic_search/interfaces/mcp_server.py
```
- Python sets `__name__ = "__main__"`
- Python sets `__package__ = None` ← This breaks relative imports!
- Relative imports fail: `ImportError: attempted relative import with no known parent package`

**Module mode (-m flag):**
```bash
python -m semantic_search.interfaces.mcp_server
```
- Python sets `__name__ = "__main__"`
- Python sets `__package__ = "semantic_search.interfaces"` ← This makes relative imports work!
- Python knows: `..` = parent of `semantic_search.interfaces` = `semantic_search`
- Relative imports work: `from ..constants` resolves to `semantic_search.constants`

### Visual Example

```
src/semantic_search/
├── constants.py
├── interfaces/
│   └── mcp_server.py    # Contains: from ..constants import ...
```

**Script mode:**
```python
__package__ = None
# Python: "What is '..'? I don't know!" ❌
```

**Module mode:**
```python
__package__ = "semantic_search.interfaces"
# Python: ".." = parent of "semantic_search.interfaces"
#       = "semantic_search"
# So "..constants" = "semantic_search.constants" ✅
```

## Best Practice Recommendation

### Use Absolute Imports Everywhere

```python
# ✅ GOOD - Absolute imports (requires editable installation)
from semantic_search.constants import DEFAULT_CHROMA_DB_PATH
from semantic_search.core.orchestrator import QueryOrchestrator
from semantic_search.models.embeddings import EmbeddingProvider
```

```python
# ❌ AVOID - Relative imports (only works with -m flag)
from ..constants import DEFAULT_CHROMA_DB_PATH
from ..core.orchestrator import QueryOrchestrator
from ..models.embeddings import EmbeddingProvider
```

### Verification

Check if package is installed:

```bash
uv pip list | grep semantic-search
# Output: semantic-search  0.1.0  /Users/leslie/llms/leslie-rag
```

Test absolute imports:

```bash
python -c "from semantic_search import QueryOrchestrator; print('✅ Works!')"
```

Check where Python finds the package:

```python
import semantic_search
print(semantic_search.__file__)
# Output: /Users/leslie/llms/leslie-rag/src/semantic_search/__init__.py
```

## Summary Table

| Import Style | Installation Required? | Works as Script? | Works as Module? | Best Practice? |
|-------------|------------------------|------------------|------------------|----------------|
| **Relative** (`from ..constants`) | ❌ No | ❌ No | ✅ Yes | ❌ Avoid |
| **Absolute** (`from semantic_search.constants`) | ✅ Yes (editable mode) | ✅ Yes | ✅ Yes | ✅ Recommended |

**Key Takeaway:** Always install your package in editable mode (`uv pip install -e .`) and use absolute imports throughout your codebase for maximum clarity and flexibility.

---

# Understanding Search Scores in RAG Systems

This section explains the different score types you'll see when using semantic search with and without reranking.

## Two-Stage Retrieval Pipeline

Modern RAG systems use a two-stage approach for better accuracy:

```
Query → [Stage 1: Vector Search] → Initial Results (e.g., 25 candidates)
                                          ↓
                                    [Stage 2: Reranking]
                                          ↓
                                   Final Results (e.g., 5 best)
```

Each stage produces different types of scores.

## Stage 1: Vector Search Scores (Cosine Similarity)

### What They Are
- **Range:** [0, 1] (normalized)
- **Type:** Cosine similarity between query and document embeddings
- **Calculation:** `similarity = 1 - cosine_distance`

### How to Interpret

| Score Range | Meaning | Quality |
|------------|---------|---------|
| 0.85 - 1.0 | Highly similar | Excellent match |
| 0.70 - 0.84 | Good similarity | Strong relevance |
| 0.50 - 0.69 | Moderate similarity | Possibly relevant |
| 0.30 - 0.49 | Low similarity | Weak relevance |
| 0.0 - 0.29 | Minimal similarity | Likely irrelevant |

### Example

```python
# Without reranking
orchestrator.query("What is Leslie Cheung famous for?", top_k=3, enable_reranking=False)
# Results:
# [
#   (chunk1, 0.87),  # Cosine similarity
#   (chunk2, 0.82),  # Cosine similarity
#   (chunk3, 0.76),  # Cosine similarity
# ]
```

### Characteristics
- ✅ Fast to compute (simple dot product of normalized vectors)
- ✅ Normalized range [0, 1] is intuitive
- ❌ Based on embedding similarity, not actual relevance
- ❌ Cannot capture complex query-document interactions

## Stage 2: Reranking Scores (Cross-Encoder Logits)

### What They Are
- **Range:** Unbounded (typically -10 to +10, but can be any value)
- **Type:** Raw logits from a cross-encoder transformer model
- **Model:** MS-MARCO MiniLM-L12-v2 (or similar)

### How to Interpret

| Score Range | Meaning |
|------------|---------|
| +5 to +10 | Extremely relevant |
| +2 to +5 | Highly relevant |
| +0.5 to +2 | Moderately relevant |
| -1 to +0.5 | Somewhat relevant |
| -3 to -1 | Low relevance |
| -10 to -3 | Minimal relevance |

**Important:** These ranges are approximate. The actual scale depends on the specific cross-encoder model being used.

### Example

```python
# With reranking enabled (default)
orchestrator.query("What is Leslie Cheung famous for?", top_k=3, enable_reranking=True)
# Results:
# [
#   (chunk2, 4.23),   # Cross-encoder logit (was 0.82 in vector search)
#   (chunk1, 2.87),   # Cross-encoder logit (was 0.87 in vector search)
#   (chunk3, -0.45),  # Cross-encoder logit (was 0.76 in vector search)
# ]
```

Notice:
- Chunk2 got reranked to #1 (cross-encoder found it more relevant)
- Chunk3 has a negative score, which is **normal** and just means lower relevance
- The ordering changed compared to cosine similarity

### Characteristics
- ✅ Much more accurate - jointly encodes query + document
- ✅ Captures semantic interactions that embeddings miss
- ✅ Trained specifically for relevance ranking (MS-MARCO dataset)
- ❌ Slower to compute (runs full transformer for each query-doc pair)
- ❌ Unbounded range can be confusing
- ❌ Scores not comparable across different queries

## Key Differences

| Aspect | Vector Search (Stage 1) | Cross-Encoder Reranking (Stage 2) |
|--------|------------------------|----------------------------------|
| **Score Type** | Cosine similarity | Logits (raw model output) |
| **Score Range** | [0, 1] | Unbounded (-∞ to +∞) |
| **Typical Range** | 0.3 to 0.95 | -10 to +10 |
| **Negative Scores?** | ❌ Never | ✅ Normal (indicates lower relevance) |
| **Model Type** | Bi-encoder (separate query/doc embeddings) | Cross-encoder (joint query+doc encoding) |
| **Speed** | Very fast (dot product) | Slower (full transformer forward pass) |
| **Accuracy** | Good for recall | Excellent for precision |
| **Use Case** | Retrieve many candidates | Refine to best results |

## When to Use Which

### Disable Reranking (Only Vector Search)
Use when you need:
- ⚡ Maximum speed (real-time applications)
- 📊 Normalized scores [0, 1] for thresholds or analytics
- 🔍 Exploratory search over large datasets

```python
orchestrator.query(
    "your query",
    top_k=10,
    enable_reranking=False  # Fast, normalized scores
)
```

### Enable Reranking (Default)
Use when you need:
- 🎯 Best precision (most accurate results)
- 📱 Showing results to end users
- 🤖 RAG for LLMs (quality matters more than speed)

```python
orchestrator.query(
    "your query",
    top_k=5,
    enable_reranking=True,  # Default: Better accuracy
    rerank_multiplier=5     # Fetch 25 candidates, rerank to top 5
)
```

## Understanding Negative Scores

### Why Are Some Reranking Scores Negative?

Cross-encoder scores are **logits**, not probabilities. The model outputs raw scores before any normalization:

```
Query: "Who is Leslie Cheung?"

Cross-encoder outputs:
  Chunk A (about Leslie Cheung's movies): +3.45    ← High relevance
  Chunk B (about Leslie Cheung's music):  +1.23    ← Medium relevance
  Chunk C (mentions "Cheung" surname):    -0.87    ← Low relevance (but still in top-k)
  Chunk D (completely unrelated):         -5.32    ← Very low relevance
```

**Negative does NOT mean "wrong" or "irrelevant"** - it just means the model scored it lower relative to other candidates.

### Should I Filter Out Negative Scores?

**Usually no.** The cross-encoder already ranked them, so if a negative score is in your top-k results, it means:
1. You asked for k results
2. It was the k-th best candidate
3. Filtering it out would give you fewer results than requested

**When to filter:**
- If you only want highly confident results
- If you're setting a quality threshold for your application
- Example: `results = [(chunk, score) for chunk, score in results if score > 0.5]`

## Practical Guidelines

### ✅ DO:
- Compare scores **within** the same query results
- Use higher scores to rank results (1st, 2nd, 3rd...)
- Trust the cross-encoder's ranking order
- Understand that negative scores are normal in reranking

### ❌ DON'T:
- Compare cross-encoder scores **across** different queries
- Treat scores as probabilities or percentages
- Assume [0, 1] range for reranking scores
- Filter out all negative scores by default
- Mix vector search scores and reranking scores

## Code Example: Checking Score Types

```python
from semantic_search import create_query_orchestrator

orchestrator = create_query_orchestrator()
orchestrator.load()

# Query with reranking
result = orchestrator.query(
    "What is Leslie Cheung famous for?",
    top_k=5,
    enable_reranking=True,
    verbose=True
)

# Check which scores you got
if result["reranking_used"]:
    print("Scores are cross-encoder logits (unbounded)")
    print("Typical range: -10 to +10")
    print("Negative scores are normal")
else:
    print("Scores are cosine similarities [0, 1]")
    print("Higher = more similar embeddings")

# Display results
for i, (chunk, score) in enumerate(result["results"], 1):
    print(f"{i}. Score: {score:+.2f} | {chunk['content'][:100]}...")
```

## Summary

| When You See... | It Means... | Valid Range | Interpretation |
|----------------|-------------|-------------|----------------|
| `reranking_used: False` | Cosine similarity scores | [0, 1] | Higher = more similar |
| `reranking_used: True` | Cross-encoder logits | Unbounded | Higher = more relevant |
| Score = 0.85 (no reranking) | Good embedding similarity | [0, 1] | Strong match |
| Score = 3.45 (reranking) | High relevance | Typically -10 to +10 | Very relevant |
| Score = -0.87 (reranking) | Lower relevance | Typically -10 to +10 | Less relevant (but still in top-k) |

**Bottom Line:** Use the scores to **rank** results within a query, not as absolute measures of quality. The cross-encoder's ordering is what matters, not the specific numeric values.
