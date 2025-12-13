两个向量的余弦相似度（cosine similarity）是衡量它们方向相似程度的指标，值域为[-1, 1]。计算公式为：
$$\cos \theta = \frac{\mathbf{a} \cdot \mathbf{b}}{||\mathbf{a}|| \cdot ||\mathbf{b}||}$$

1. 使用 NumPy（最基础、手动计算）

示例向量
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

计算点积
dot_product = np.dot(a, b)
np.dot(a,b) = $ a \cdot b = \|a\| \|b\| \cos \theta $

计算范数
norm_a = np.linalg.norm(a)
norm_b = np.linalg.norm(b)

余弦相似度
cosine_similarity = dot_product / (norm_a \* norm_b)

2. 使用 PyTorch（适用于 GPU 和深度学习）
   a = torch.tensor([1., 2., 3.])
   b = torch.tensor([4., 5., 6.])

需要添加维度（unsqueeze）以匹配函数要求

sim = cosine_similarity(a.unsqueeze(0), b.unsqueeze(0))
