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
