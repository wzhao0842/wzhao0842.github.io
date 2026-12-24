+++
date = '2026-12-22T22:16:29-08:00'
draft = false
title = 'Markdown Syntax'
+++

# 一级标题
展示内容阿爸阿爸阿爸
阿爸阿爸阿爸阿爸阿爸
阿爸阿爸阿爸阿爸阿爸

## 二级标题
展示内容阿爸阿爸阿爸
阿爸阿爸阿爸阿爸阿爸
阿爸阿爸阿爸阿爸阿爸

### 三级标题
展示内容阿爸阿爸阿爸
阿爸阿爸阿爸阿爸阿爸
阿爸阿爸阿爸阿爸阿爸

#### 四级标题
展示内容阿爸阿爸阿爸
阿爸阿爸阿爸阿爸阿爸
阿爸阿爸阿爸阿爸阿爸

##### 五级标题
展示内容阿爸阿爸阿爸
阿爸阿爸阿爸阿爸阿爸
阿爸阿爸阿爸阿爸阿爸

###### 六级标题
展示内容阿爸阿爸阿爸
阿爸阿爸阿爸阿爸阿爸
阿爸阿爸阿爸阿爸阿爸

**加粗**
*斜体* 
***加粗斜体***
~~删除线~~
`np.array`

**无序列表**
- Machine Learning
  - Supervised Learning
  - Unsupervised Learning
- Deep Learning
  - CNN
  - RNN

**有序列表**
1. Forward Propagation
2. Calculate Loss
3. Backward Propagation
4. Update Weights

**多行代码**
```python
import numpy as np

a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print(a + b)
```

**行内公式**
假设输入为 $x$，权重为 $W$，则输出为 $z=xW+b$。

**数学行内公式**
假设输入为 $x$，权重为 $W$，则输出为 $z=xW+b$。

**独立公式** 
$$
z = xW + b
$$

**矩阵**
$$
W =
\begin{bmatrix}
w_{11} & w_{12} & w_{13} \\
w_{21} & w_{22} & w_{23}
\end{bmatrix}
$$

**推导**
$$
\begin{aligned}
L &= -\ln(s_{\text{dog}}) \\
  &= -\ln\left(
      \frac{e^{z_{\text{dog}}}}
      {\sum_j e^{z_j}}
      \right) \\
  &= -z_{\text{dog}} + \ln\left(\sum_j e^{z_j}\right)
\end{aligned}
$$