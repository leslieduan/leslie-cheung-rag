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
