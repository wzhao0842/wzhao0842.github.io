+++
date = '2026-12-21T16:17:37-08:00'
draft = false
title = '训练并测试 KNN 的基本框架和 NumPy 的基本操作'
tags = ['knn', 'numpy', 'load_cifar']
math = true
summary = '从两个 Python loops 到一次矩阵乘法，看看 NumPy 如何计算所有样本对的 L2 distance，再用最近邻投票预测 label。'
+++

在 CS231n 的 KNN 作业里，我想弄清楚一个问题：把两层 `for` 循环都去掉以后，NumPy 怎么知道哪张 test image 应该和哪张 training image 比较？

答案藏在 **distance matrix 的行和列** 里。每一行对应一个 test example，每一列对应一个 training example。无论用几个 loop，矩阵中同一个位置都应该得到相同的距离。

## 1. 从 CIFAR-10 到 distance matrix

用 `load_CIFAR10` 读取图片和 labels 后，先把每张图片展平成一个 feature vector。CIFAR-10 的每张图片有 32 × 32 × 3 = 3072 个像素通道值。用这些值作为 features 时，D 就是 3072。

| 符号 | 含义 | 对应的 NumPy 表达式 |
|---|---|---|
| N | training examples 的数量 | `X_train.shape[0]` |
| M | test examples 的数量 | `X_test.shape[0]` |
| D | 每个 example 的 features 数量 | `X_train.shape[1]` |

```python
import numpy as np

X_train = X_train.reshape(X_train.shape[0], -1).astype(np.float64, copy=False)
X_test = X_test.reshape(X_test.shape[0], -1).astype(np.float64, copy=False)
```

`reshape` 保留样本数量，用 `-1` 让 NumPy 推断每行的长度。提前转换为浮点数可以避免原始 `uint8` 像素在减法或平方时发生整数溢出。

$$
X_{\mathrm{train}}\in\mathbb{R}^{N\times D},
\qquad
X_{\mathrm{test}}\in\mathbb{R}^{M\times D}
$$

记测试矩阵为 X，训练矩阵为 Y。两个矩阵每行存一个样本。第 i 个 test example 和第 j 个 training example 之间的 Euclidean distance（L2 distance）为

$$
d_{ij}=\sqrt{\sum_{r=1}^{D}(X_{ir}-Y_{jr})^2}.
$$

这里用 r 遍历 features，把 k 留给 KNN 中的邻居数量。所有距离放在一起，就得到 shape 为 `(M, N)` 的 `dists`。

## 2. Two loops：每次计算一个距离

下面的三个方法都接收 `X_test` 作为参数 `X`，并从 `self.X_train` 读取训练数据。

```python
def compute_distances_two_loops(self, X):
    num_test = X.shape[0]
    num_train = self.X_train.shape[0]
    dists = np.zeros((num_test, num_train))

    for i in range(num_test):
        for j in range(num_train):
            diff = self.X_train[j] - X[i]
            dists[i, j] = np.sqrt(np.sum(diff ** 2))

    return dists
```

`diff` 的 shape 是 `(D,)`。先逐元素平方，再对全部 D 个 features 求和，最后开平方，得到一个标量。由于差值会被平方，交换减法顺序不影响结果。

## 3. One loop：每次计算一整行

固定第 i 个 test example 后，内层循环做的事情就是让所有 training examples 减去同一个 `X[i]`。这个操作可以交给 NumPy 的 **broadcasting**。

```python
def compute_distances_one_loop(self, X):
    num_test = X.shape[0]
    num_train = self.X_train.shape[0]
    dists = np.zeros((num_test, num_train))

    for i in range(num_test):
        diff = self.X_train - X[i]
        dists[i, :] = np.sqrt(np.sum(diff ** 2, axis=1))

    return dists
```

### Broadcasting 如何匹配 shape？

NumPy 从最右侧开始逐个比较维度。缺少的维度按 1 处理。每一对维度必须相等，或者其中一个为 1。长度为 1 的维度可以在运算中按需扩展，通常无需先复制输入数据。

| Expression | Shape | 每一步的含义 |
|---|---|---|
| `self.X_train` | `(N, D)` | N 个训练样本 |
| `X[i]` | `(D,)` | 对齐时视为 `(1, D)` |
| `self.X_train - X[i]` | `(N, D)` | 每个训练样本与同一个测试样本相减 |
| `np.sum(diff ** 2, axis=1)` | `(N,)` | 每个训练样本得到一个距离平方 |
| `dists[i, :]` | `(N,)` | 保存开平方后的 N 个距离 |

### 为什么是 axis=1？

对于 shape 为 `(N, D)` 的二维数组，`axis=1` 表示沿第 1 号轴求和，也就是把**每一行的 D 列相加**。结果保留 N 个样本。若写成 `axis=0`，就会把不同样本的同一个 feature 加起来，得到 D 个数。

```python
a = np.array([[1, 2, 3],
              [4, 5, 6]])

print(a.sum(axis=1))  # [ 6 15]
print(a.sum(axis=0))  # [5 7 9]
```

## 4. No loops：一次计算整个矩阵

如果直接写 `X[:, None, :] - self.X_train[None, :, :]`，就会生成 shape 为 `(M, N, D)` 的差值数组。我只需要每对图片的距离，能不能避免保存每一个 feature 的差值？

### 展开 L2 distance 的平方

把两张图片分别写成列向量 x 和 y。下标 2 表示 L2 norm，上标 2 表示对这个 norm 平方。

$$
\begin{aligned}
\lVert x-y\rVert_2^2
&=(x-y)^T(x-y)\\
&=x^Tx-x^Ty-y^Tx+y^Ty\\
&=x^Tx+y^Ty-2x^Ty.
\end{aligned}
$$

因为实向量的内积是标量，两个交叉项相等。前两项只取决于各自的样本，每个样本算一次就够了。最后一项需要计算所有样本对的 dot product，可以用矩阵乘法完成。

```python
def compute_distances_no_loops(self, X):
    train_sq = np.sum(self.X_train ** 2, axis=1)
    test_sq = np.sum(X ** 2, axis=1)
    cross = X @ self.X_train.T

    dists_sq = test_sq[:, None] + train_sq[None, :] - 2 * cross
    return np.sqrt(np.maximum(dists_sq, 0.0))
```

### 为什么需要 None？

`np.sum(..., axis=1)` 默认移除被求和的轴。因此 `test_sq` 和 `train_sq` 最初都是一维数组。只有加上 `None` 后，才分别得到列向量和行向量的形状。

| Expression | Shape |
|---|---|
| `test_sq` | `(M,)` |
| `train_sq` | `(N,)` |
| `test_sq[:, None]` | `(M, 1)` |
| `train_sq[None, :]` | `(1, N)` |
| `test_sq[:, None] + train_sq[None, :]` | `(M, N)` |
| `X @ self.X_train.T` | `(M, N)` |

假设有两个 test examples 和三个 training examples。用 a 表示测试样本的平方范数，用 b 表示训练样本的平方范数。Broadcasting 的效果等价于

$$
\begin{bmatrix}
a_1&a_1&a_1\\
a_2&a_2&a_2
\end{bmatrix}
+
\begin{bmatrix}
b_1&b_2&b_3\\
b_1&b_2&b_3
\end{bmatrix}.
$$

这样第 i 行、第 j 列就同时拿到了第 i 个测试样本和第 j 个训练样本的平方范数。

### 矩阵乘法如何对应到内积？

`X` 的 shape 是 `(M, D)`，`self.X_train.T` 的 shape 是 `(D, N)`。相乘后，第 i 行、第 j 列正好是这两个样本的内积：

$$
(XY^T)_{ij}=\sum_{r=1}^{D}X_{ir}Y_{jr}.
$$

因此，`2 * cross` 一次算出了所有样本对的交叉项。理论上距离平方非负，但浮点舍入可能产生很小的负数。开平方之前用 `np.maximum` 把这些负值截为 0，可以避免出现 `NaN`。

三种方法在常规矩阵乘法下的时间复杂度都是 **O(MND)**。Vectorization 减少了 Python 循环的开销，还能利用优化过的矩阵乘法。若 `(M, N)` 本身也太大，可以分批处理 test examples。

## 5. 从 distance matrix 预测 label

`dists[i]` 的第 j 个元素代表距离，`self.y_train[j]` 才是对应的 label。先用距离找出最近的 k 个训练样本的索引，再查找 labels 并投票。

```python
def predict_labels(self, dists, k=1):
    num_test, num_train = dists.shape
    if not 1 <= k <= num_train:
        raise ValueError("k must be between 1 and num_train")

    y_pred = np.empty(num_test, dtype=self.y_train.dtype)
    for i in range(num_test):
        nearest_idx = np.argsort(dists[i], kind="stable")[:k]
        closest_y = self.y_train[nearest_idx]
        y_pred[i] = np.bincount(closest_y).argmax()

    return y_pred
```

以一个 test example 为例，假设 `k=3`：

```python
distances = np.array([4.0, 1.0, 3.0, 2.0])
labels = np.array([0, 2, 1, 2])

idx = np.argsort(distances)[:3]  # [1, 3, 2]
votes = labels[idx]             # [2, 2, 1]
counts = np.bincount(votes)     # [0, 1, 2]
prediction = counts.argmax()    # 2
```

- `np.argsort` 返回按距离从小到大排列的索引数组。上面的函数使用稳定排序，距离相同时保留原始样本顺序。
- `np.bincount` 适用于一维非负整数 labels。`counts[c]` 表示类别 c 获得的票数。
- `argmax()` 返回最大值第一次出现的索引。因此票数相同时，这段代码选择编号更小的类别。

这里的 **no loops** 只描述距离计算。投票阶段依然可以逐行处理。

---

## 6. 训练和测试 KNN 的基本框架

### Step 1 · 准备 training data 和 test data

训练集为 `X_train, y_train`，测试集为 `X_test, y_test`。先留出 test set，选择 k 时只使用 training set。

### Step 2 · 理解 KNN 的 training

在这个实现里，KNN 的 `train` 方法只需要保存样本和对应的 labels。真正的距离计算发生在 prediction 阶段。

```python
def train(self, X, y):
    self.X_train = X
    self.y_train = y
```

### Step 3 · 用 cross-validation 选择 k

以 5-fold cross-validation 为例：

1. 将 training set 分成 5 个 folds，保证每个样本和它的 label 使用相同的划分。
2. 每轮取 4 个 folds 作为训练数据，剩下 1 个作为 validation fold。
3. 在当前轮的训练数据上调用 `train`，计算 validation samples 到训练样本的距离。对每个候选 k 分别投票并记录 validation accuracy。
4. 轮换 5 次，让每个 fold 都做一次 validation。比较各个 k 的平均 validation accuracy，选出表现最好的 k。

同一轮里，改变 k 只会改变参与投票的邻居数量。可以复用同一份 distance matrix，甚至复用排序后的索引。

### Step 4 · 用完整 training set 训练，再做最终测试

选定 `best_k` 后，重新保存完整训练集，再对一直保留的 test set 做预测。假设 `model` 是包含前面这些方法的 KNN 实例：

```python
model.train(X_train, y_train)
dists = model.compute_distances_no_loops(X_test)
y_pred = model.predict_labels(dists, k=best_k)
test_accuracy = np.mean(y_pred == y_test)
print(f"Test accuracy: {test_accuracy:.2%}")
```

如果根据 test accuracy 反复调整 k，测试集就参与了模型选择。把它留到最后，才能更可靠地评估模型在新样本上的表现。

## 7. Takeaways

我理解这三种实现的关键，是跟踪每一步保留了哪些轴。Two loops 每次计算一个元素，one loop 每次计算一行，no loops 一次算出整张矩阵。无论代码怎么改，**第 i 行始终对应同一个 test example，第 j 列始终对应同一个 training example**。只要这个对应关系成立，就能用训练集的索引查到正确的 label。
