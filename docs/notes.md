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
