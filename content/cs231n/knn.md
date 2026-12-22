+++
date = 2026-12-21T16:17:37-08:00
draft = false
title = '训练并测试 KNN 的基本框架和 NumPy 的基本操作'
tags = ['knn', 'numpy', 'load_cifar']
math = true
+++

给定一张测试图片，KNN（K-Nearest Neighbors）会找出训练集中距离它最近的 k 张图片，让它们投票决定分类结果。这里最值得动手试的是距离计算。同一个 distance matrix，可以一次算一个元素、一次算一行，也可以一次算出整张矩阵。

下面用两张测试图片和三张训练图片的简化数据走一遍。文中的 Python 代码块可以按顺序运行。

## 1. 从图片到 distance matrix

把每张图片展平成一行。以 CIFAR-10 为例，一张 RGB 图片有 32 × 32 × 3 = 3072 个特征。为了方便手算，下面每个样本只保留两个特征。

| 变量 | Shape | 含义 |
|---|---|---|
| `X_train` | `(N, D)` | N 个训练样本，每个有 D 个特征 |
| `y_train` | `(N,)` | 每个训练样本的类别 |
| `X_test` | `(M, D)` | M 个测试样本 |
| `y_test` | `(M,)` | 最终评估时使用的真实类别 |
| `dists` | `(M, N)` | 每个测试样本到每个训练样本的距离 |

```python
import numpy as np

X_train = np.array([[0, 0], [3, 4], [3, 0]], dtype=np.float64)
y_train = np.array([0, 1, 1])
X_test = np.array([[0, 0], [3, 5]], dtype=np.float64)
y_test = np.array([0, 1])
```

如果原始图片是 `uint8`，先用 `X_train.reshape(len(X_train), -1).astype(np.float64)` 展平并转换类型，测试集也做同样的处理。这样可以避免像素相减或平方时发生整数溢出。

记第 i 个测试样本为 x，第 j 个训练样本为 y。它们之间的欧几里得距离是

$$
\mathrm{dists}_{ij}=\lVert x-y\rVert_2
=\sqrt{\sum_{r=1}^{D}(x_r-y_r)^2}.
$$

这里用 r 遍历特征，把 k 留给邻居数量。第一张测试图片是原点，到三个训练样本的距离依次为 0、5、3，所以第一行应该是 `[0, 5, 3]`。

## 2. 两层循环，每次算一个距离

```python
def compute_distances_two_loops(X, X_train):
    dists = np.zeros((len(X), len(X_train)))
    for i in range(len(X)):
        for j in range(len(X_train)):
            diff = X[i] - X_train[j]
            dists[i, j] = np.sqrt(np.sum(diff ** 2))
    return dists
```

外层循环选测试样本，内层循环选训练样本。`diff` 的 shape 是 `(D,)`。平方后把 D 个数加起来，再开平方，就得到一个标量。

## 3. 一层循环，每次算一行

固定第 i 个测试样本后，内层循环一直在用同一个 `X[i]`。能不能让训练集的每一行同时减去它？

```python
def compute_distances_one_loop(X, X_train):
    dists = np.zeros((len(X), len(X_train)))
    for i in range(len(X)):
        diff = X_train - X[i]
        dists[i, :] = np.sqrt(np.sum(diff ** 2, axis=1))
    return dists
```

### Broadcasting 怎样对齐数组？

NumPy 从最右边的维度开始比较。两个维度大小相同，或者其中一个是 1，就可以匹配。缺少的维度在左侧按 1 处理。大小为 1 的维度可以在计算时重复使用同一份数据。

在 `X_train - X[i]` 中，`(N, D)` 和 `(D,)` 对齐时，后者相当于 `(1, D)`。因此每个训练样本都会减去同一个测试样本。

以第二个测试样本 `[3, 5]` 为例：

| 训练样本 | 相减后 | 逐元素平方 | 每行求和 |
|---|---|---|---|
| [0, 0] | [−3, −5] | [9, 25] | 34 |
| [3, 4] | [0, −1] | [0, 1] | 1 |
| [3, 0] | [0, −5] | [0, 25] | 25 |

这里 `axis=1` 把同一行的各列加起来，消去特征维度，得到 shape 为 `(N,)` 的数组。再开平方，就得到第二行 `[√34, 1, 5]`。

## 4. 去掉显式循环，一次算完整张矩阵

逐对相减也能用 broadcasting 完成，但差值数组的 shape 会达到 `(M, N, D)`。展开距离公式，就能用矩阵乘法避免这个三维数组。

### 从一对样本开始

把 x 和 y 写成实数列向量。下标 2 代表 L2 norm，上标 2 表示把这个长度平方。

$$
\begin{aligned}
\lVert x-y\rVert_2^2
&=(x-y)^T(x-y)\\
&=x^Tx-x^Ty-y^Tx+y^Ty\\
&=x^Tx+y^Ty-2x^Ty.
\end{aligned}
$$

两个交叉项都是标量，且互为转置，所以它们相等。前两项分别只依赖一个样本，可以先算好，剩下的点积交给矩阵乘法。

```python
def compute_distances_no_loops(X, X_train):
    test_sq = np.sum(X ** 2, axis=1)              # (M,)
    train_sq = np.sum(X_train ** 2, axis=1)       # (N,)
    dots = X @ X_train.T                          # (M, N)
    dists_sq = test_sq[:, None] + train_sq[None, :] - 2 * dots
    return np.sqrt(np.maximum(dists_sq, 0.0))
```

浮点计算可能让理论上为零的距离平方变成很小的负数。开平方前用 `np.maximum` 把负值截到 0，避免产生 NaN。

### 为什么要加 None？

`np.sum(..., axis=1)` 默认会消去一个维度。所以 `test_sq` 和 `train_sq` 都是一维数组。加上 `None` 后，才有了明确的行、列方向。

| 表达式 | Shape | 示例 |
|---|---|---|
| `test_sq[:, None]` | `(M, 1)` | `[[0], [34]]` |
| `train_sq[None, :]` | `(1, N)` | `[[0, 25, 9]]` |

相加时，测试样本的平方和沿每行重复，训练样本的平方和沿每列重复。把广播过程写成矩阵就能看到每个位置配对的是哪两个数。

$$
\begin{bmatrix}0&0&0\\34&34&34\end{bmatrix}
+
\begin{bmatrix}0&25&9\\0&25&9\end{bmatrix}
=
\begin{bmatrix}0&25&9\\34&59&43\end{bmatrix}.
$$

### 为什么矩阵乘法里转置的是训练集？

公式把 x、y 写成列向量，代码却把每个样本存成一行。为了让测试集的每一行和训练集的每一行做点积，就要把训练集转置。

$$
\underbrace{X_{\mathrm{test}}}_{M\times D}
\underbrace{X_{\mathrm{train}}^T}_{D\times N}
=
\underbrace{\begin{bmatrix}0&0&0\\0&29&9\end{bmatrix}}_{M\times N}.
$$

例如第二行第二列的点积是 3 × 3 + 5 × 4 = 29。对应的距离平方是 34 + 25 − 2 × 29 = 1，和一层循环算出的结果一致。

$$
\mathrm{dists}=
\sqrt{\begin{bmatrix}0&25&9\\34&1&25\end{bmatrix}}
=\begin{bmatrix}0&5&3\\\sqrt{34}&1&5\end{bmatrix}.
$$

这里的平方根对每个元素单独计算。用 NumPy 验证三种写法：

```python
dists = compute_distances_no_loops(X_test, X_train)
np.testing.assert_allclose(dists, compute_distances_two_loops(X_test, X_train))
np.testing.assert_allclose(dists, compute_distances_one_loop(X_test, X_train))
print(dists)
```

三种方法都需要计算 M × N 对样本的距离。Vectorization 把大量重复计算交给 NumPy 优化过的数组运算和矩阵乘法。若距离矩阵本身也太大，可以把测试集分批处理。

## 5. 根据距离预测 label

```python
def predict_labels(dists, y_train, k=1):
    if not 1 <= k <= len(y_train):
        raise ValueError("k 必须在 1 和训练样本数之间")
    y_pred = np.empty(len(dists), dtype=y_train.dtype)
    for i, row in enumerate(dists):
        nearest_idx = np.argsort(row, kind="stable")[:k]
        closest_y = y_train[nearest_idx]
        y_pred[i] = np.bincount(closest_y).argmax()
    return y_pred
```

以第一行距离 `[0, 5, 3]` 为例，取 k = 3。

| 操作 | 结果 | 含义 |
|---|---|---|
| `np.argsort(row)` | `[0, 2, 1]` | 按距离升序排列的训练样本索引 |
| `y_train[nearest_idx]` | `[0, 1, 1]` | 按距离排列的类别 |
| `np.bincount(closest_y)` | `[1, 2]` | 类别 0 有一票，类别 1 有两票 |
| `.argmax()` | `1` | 得票最多的类别编号 |

这里的 label 必须是非负整数。票数相同时，`argmax()` 返回第一个最大值的位置，因此编号较小的类别胜出。

有意思的是，第一张测试图片和类别 0 的训练图片完全相同。取 k = 1 时它会被分到类别 0，取 k = 3 时另外两票却把结果改成了类别 1。该怎么选 k 呢？

## 6. 先用 cross-validation 选 k，再做最终测试

1. **划分数据。** 留出 test set。接下来只使用训练集选择 k。
2. **轮换验证。** 以 5-fold cross-validation 为例，把训练集分成 5 份。每轮用其中 4 份训练，剩下 1 份验证，直到每份都做过一次 validation set。特征和标签要使用相同的划分索引。
3. **比较候选值。** 对每个 k，计算 5 轮 validation accuracy 的平均值，选择平均准确率最高的 k。同一轮中，改变 k 只会改变投票范围，可以复用距离矩阵。
4. **重新训练并测试。** 用完整训练集保存样本和标签，再用选好的 k 对测试集预测，最后用真实标签计算 test accuracy。

在 CS231n 的 KNN 类里，训练就是把数据存进 `self.X_train` 和 `self.y_train`。本文把它们作为函数参数传入，方便单独运行。

下面假设已经选好 k = 1，演示最后一步。开头的三条训练数据仅用于手算，实际做 5 折验证需要更多样本。

```python
best_k = 1
y_pred = predict_labels(dists, y_train, k=best_k)
accuracy = np.mean(y_pred == y_test)
print(y_pred)  # [0 1]
print(f"Test accuracy: {accuracy:.1%}")  # 100.0%
```

这个准确率只说明两个示例都预测正确。真正评估模型时，如果看过测试结果后又回头调整 k，测试集就参与了选参，最终分数也就难以反映模型在新数据上的表现。
