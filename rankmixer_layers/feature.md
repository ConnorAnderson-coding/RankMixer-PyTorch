# Feature Engineering
## 一、用户画像特征（User Profile Features）
### 1. 用户的年龄（Age）
给定一组用户的年龄数据：
$$
\mathrm{Age=\{age_1,age_2,...,age_n\}}\\[1ex]
\mathrm{age_i}\in \mathrm{[0,100]}
$$
#### 等距分桶
我们在这里对用户的年龄做等距分桶：
$$
\begin{aligned}
[0,10) &\rightarrow B_1\\
[10,20) &\rightarrow B_2\\
[20,30) &\rightarrow B_3\\
[30,40) &\rightarrow B_4\\
...\\
[90,100) &\rightarrow B_{10}\\
\end{aligned}
$$
每个桶的索引为：
$$
\mathrm{Index}(B_i)=i-1
$$
把每个桶转为独热编码（One-Hot Encoding）：
$$
\begin{aligned}
B_1 &\rightarrow [1,0,0,0,0,0,0,0,0,0]\\
B_2 &\rightarrow [0,1,0,0,0,0,0,0,0,0]\\
...\\
B_{10} &\rightarrow [0,0,0,0,0,0,0,0,0,1]
\end{aligned}
$$
然后设置一张Embedding速查表，用户快速获取年龄的Embedding向量：
```python
import torch
import torch.nn as nn

age_embedding = nn.Embedding(num_embeddings = 10, embedding_dim = 4)

# b2 = [1,4]
# 取出第二个桶所对应的Embedding向量
b2 = age_embedding(torch.tensor([1]))
```
等距分桶的优点：
- 等距分桶的实现非常简单，是工业界最常见的处理连续特征的做法
- 等距分桶把年龄分成多个等距区间（一个等距区间就是一个“桶”），让模型能够学习到不同年龄段的用户特征
- 等距分桶还可以消除噪声。

等距分桶的缺点：
- 每个桶中的样本量可能差异很大（比如$[30,40)$区间内的样本量远远多于$[90,100)$区间内的样本量），导致模型对处于长尾分布的小样本量桶的特征学习不够充分。
- 临界值问题，比如49.9岁和50.1岁的区别非常小，可是两者会被划分到两个不同的桶里。
#### 等频分桶
等频分桶的核心思想是：保证每一个桶内的样本量差不多，避免出现“空桶”或者“爆满桶”。

我们可以利用pandas库里的API来实现等频分桶：
```python
import pandas as pd
# [API] pandas.qcut(x, q, labels=None,duplicates='raise')
# x表示待分桶的数据，必须是一维的。q通常表示桶的个数。
# labels表示每个桶的标签，一般要求len(labels)=q
# labels=False时直接返回每个元素所属的桶的索引(从0开始)
# duplicates表示重复边界处理，如果重复值太多导致分位数重合，则按照duplicates参数处理：
# duplicates='raise'，默认值，此时直接报错
# duplicates='drop'，此时会抛弃重复边界，最终的分桶数小于q

data = [0.1,1.4,5.9,8.8,27.3,...]
indices = pd.qcut(data, q=4, labels=False,duplicates='drop')

print(indices)
# 输出类似: [0, 0, 0, 1, 1, 2, 2, 3, 3, 3]
```
