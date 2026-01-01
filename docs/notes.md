# Cosine Similarity Notes

## Definition

两个向量的余弦相似度（cosine similarity）是衡量它们方向相似程度的指标，值域为 [-1, 1]。

计算公式为：

```
cos θ = (a · b) / (||a|| · ||b||)
```

其中：
- `a · b` 是向量点积（dot product）
- `||a||` 和 `||b||` 是向量的范数（norm/magnitude）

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

```
normalized_vector = vector / ||vector||₂
```

其中 `||vector||₂` 是向量的 L2 范数（欧几里得长度）：

```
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
```
sqrt(0.6² + 0.8²) = sqrt(0.36 + 0.64) = sqrt(1.0) = 1.0 ✓
```

### Why L2 Normalization for Similarity?

归一化后的向量有一个重要性质：**余弦相似度等于点积**

**未归一化时：**
```
cosine_similarity(a, b) = (a · b) / (||a|| · ||b||)
```
需要计算两个范数和一个除法。

**归一化后：**
```
||a||₂ = 1, ||b||₂ = 1
cosine_similarity(a, b) = (a · b) / (1 · 1) = a · b
```
只需计算点积！

### Performance Benefits

**速度对比（1000 个向量，384 维）：**

```python
# 未归一化：需要计算范数
for query in queries:
    for doc in docs:
        sim = np.dot(query, doc) / (np.linalg.norm(query) * np.linalg.norm(doc))

# 归一化：只需点积
for query_norm in queries_normalized:
    similarities = docs_normalized @ query_norm  # 向量化点积
```

**收益：**
- ✅ **更快**：避免重复计算范数（每个 query 计算一次而非 N 次）
- ✅ **向量化**：可以用矩阵乘法一次计算所有相似度
- ✅ **数值稳定**：归一化向量避免了大范数导致的数值问题

### Implementation in Our Code

**Indexing** (`indexer.py`)
```python
# 在建立索引时归一化并存储
embeddings = model.encode(chunks, normalize_embeddings=True)
# embeddings 的每一行满足 ||embedding||₂ = 1
```

**Searching** (`searcher.py`)
```python
# 查询时也归一化
query_embedding = model.encode([query], normalize_embeddings=True)[0]

# 计算相似度：直接点积即可
similarities = self.embeddings @ query_embedding  # 等价于 cosine similarity
```

**关键代码位置：**
- `src/semantic_search/indexer.py:127` - 索引时归一化
- `src/semantic_search/searcher.py:77` - 搜索时归一化
- `src/semantic_search/searcher.py:86` - 点积计算相似度

## Optimization: Normalized Vectors

当向量已经归一化（normalized）时，||a|| = ||b|| = 1，因此：

```
cos θ = (a · b) / (1 · 1) = a · b
```

这时余弦相似度等于点积，计算更快！

**Example in our code:**

```python
# 归一化后存储
embeddings = model.encode(documents, normalize_embeddings=True)

# 搜索时只需点积
scores = embeddings @ query_embedding  # 等价于 cosine similarity
```

## Interpretation

- **1.0**: 完全相同方向（完全相似）
- **0.0**: 正交（无相关性）
- **-1.0**: 完全相反方向（完全不同）

语义搜索中通常值在 0.3 到 0.95 之间。
