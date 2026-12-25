+++
date = '2026-12-21T16:14:43-08:00'
draft = false
tags = ['softmax', 'loss', '求radients','linear classifier']
title = 'Softmax函数，loss，和gradients'
math = true
+++
<!-- 
1. [raw scores: c1, c2 .. cc]
2. [-np.max()]
3. [exp(c1), exp(c2)...]
4. [/np.sum()]
5. loss = -log(softmax[y[i]])

5: -softmax()

np.reshape -->


# 从 Softmax 到 Backpropagation

> 假设我们有一个简单的线性分类器（Linear Classifier），
> 用于解决一个包含 $C$ 个类别的多分类问题。
>
> 每个神经元拥有独立的weights和bias，将接收输入样本的 $D$ 个特征，通过加权求和并加上bias，得到对应类别的分数（score）。
>
> 接下来，我们使用 Softmax 将这 $C$ 个分数转换为概率分布，
> 并结合数据正确标签 $y_i$ 计算交叉熵损失（Cross-Entropy Loss）。

---

## 1. Softmax和求loss
设$X_{\text{train}} \in \mathbb{R}^{N \times D}$表示$N$个training数据, 每个数据有$D$个features。
设$W \in \mathbb{R}^{D \times C}$表示$C$个神经元，每个神经元有$D$个权重。

第一步把bias与矩阵计算结合起来：给每个training数据的尾巴加上1，给每个权重向量的尾巴加上bias。然后求$X_{\text{train}} \cdot W \in \mathbb{R}^{N \times C}$, 表示每个数据对应每个神经元的加权求和的score。

接着对于这个$N \times C$矩阵里的每个score，我们对其减去对应数据类别的最大值(normalization), 转化成softmax概率，然后求负log得出loss。

## 2. 求dW （权重和bias的gradients）
让我们来求参数的gradients，只考虑数据集的一个数据$X$：

设$a_i = XW_i$，数据$X$通过第i个神经元加权求和的score。

设$S_i = \frac{e^{a_i}}{e^{a_1} + e^{a_2} + ... + e^{a_c}}$，$a_i$被Softmax后的概率。

设$L = -\ln{S_{y_i}}$，数据$X$的loss。其中$y_i$为数据$X$的真实标签。

现在我们想求$\frac{dL}{dW_1}$，$\frac{dL}{dW_2}$，...，$\frac{dL}{dW_c}$。（$W$全部都是vectorized变量）

### 推导过程
$$\frac{\partial L}{\partial W_i} = \frac{\partial L}{\partial a_i}\cdot \frac{\partial a_i}{\partial W_i}$$

将Softmax公式代入Loss，并对$a_i$求偏导：

$$
\begin{aligned}
\frac{\partial L}{\partial a_i}
&=\frac{\partial}{\partial a_i}
\left(-\ln(S_{y_i})\right)\\[6pt]
&=\frac{\partial}{\partial a_i}
\left(-\ln\frac{e^{a_{y_i}}}{\sum_{j=1}^{C}e^{a_j}}\right)\\[6pt]
&=\frac{\partial}{\partial a_i}
\left(-a_{y_i}+\ln\left(\sum_{j=1}^{C}e^{a_j}\right)\right)\\[6pt]
&=\frac{\partial(-a_{y_i})}{\partial a_i}
+\frac{e^{a_i}}{\sum_{j=1}^{C}e^{a_j}}\\[6pt]
&=\frac{\partial(-a_{y_i})}{\partial a_i}+S_i\\[6pt]
&=
\begin{cases}
S_i-1, & i=y_i\\
S_i, & i\neq y_i
\end{cases}
\end{aligned}
$$

由于 $a_i=XW_i$，因此：

$$
\frac{\partial a_i}{\partial W_i}=X^T
$$

将以上两个结果相乘：

$$
\boxed{
\frac{\partial L}{\partial W_i}
=
\begin{cases}
X^T(S_i-1), & i=y_i\\
X^TS_i, & i\neq y_i
\end{cases}
}
$$

其中第$i$个神经元中的第$k$个权重的gradient等于$\frac{\partial L}{\partial W_i}$向量的第$k$个值。

将结果扩展至整个training数据batch：对于第$t$个数据，第$i$个神经元中的第$k$个权重的gradient等于$\frac{\partial L_t}{\partial W_i} = \frac{\partial L_t}{\partial a_{t,i}} \cdot \frac{\partial a_{t, i}}{\partial W_i}$向量中的第$k$个值。

## 3. Vectorized Numpy Implementation

```python
    def softmax_loss_vectorized(W, X, y, reg):
    # Initialize the loss and gradient to zero.
    loss = 0.0
    dW = np.zeros_like(W)

    num_train = X.shape[0]
    rows = np.arange(num_train)

    scores = X @ W
    scores -= np.max(scores, axis=1, keepdims=True)

    exp_scores = np.exp(scores)
    normalizers = np.sum(exp_scores, axis=1)
    probs = exp_scores / normalizers[:, None]

    loss = np.mean(np.log(normalizers) - scores[rows, y])
    loss += reg * np.sum(W * W)

    probs[rows, y] -= 1
    dW = X.T @ probs / num_train
    dW += 2 * reg * W
    return loss, dW
```

### 1.求loss
先求一个`N x C`维度的矩阵`score`，其中`score[t][i]`代表第$t$个数据通过第$i$个神经元加权求和的值。紧接着对第$i$行的`scores`减去第$i$行的最大值来防止softmax中的指数运算溢出，再exponentiate得到`exp_scores`。然后对于softmax分成两步，先算分母`normalizer`，再算`probs = exp_scores / normalizers`。最后算loss要拆分，因为$S_i$可能过小。最后把loss加上regularization。

### 2.求dW
对于第$t$个数据$X_t$, 

$$
\boxed{
\frac{\partial L_t}{\partial W_i}
=
\begin{cases}
X^T(S_{t, i}-1), & i=y_{t, i}\\
X^TS_{t, i}, & i\neq y_{t, i}
\end{cases}
}
$$

于是对于真实标签$y_{t, i}$对应的类别，我们把$S_{y_{t, i}}$减去1。

因此第$i$个神经元的第$k$个权重等于全部$n$个数据的“第$k$个feature乘以对应$S_{t, i}$的和”，取平均值。

最后加上regularization的gradient。


