+++
title = 'CS231n Lecture 1 - Image Classification'
date = 2026-12-19
draft = false
tags = ['Machine Learning', 'KNN']
categories = ['Computer Vision']
+++

## Introduction

今天开始学习 Stanford CS231n。\
Image Classification 的目标是给定一张图片，
预测它所属的类别。

## K-Nearest Neighbors

KNN 是一种 supervised learning algorithm。
ß
它的主要步骤包括：

1. 计算 test image 和所有 training images 的距离。
2. 找到距离最近的 K 个样本。
3. 使用 majority voting 预测类别。

## Python Implementation

```python
import numpy as np

def l2_distance(x, y):
    return np.linalg.norm(x - y)
```

## Summary

KNN 的训练成本较低，但是预测成本会随着
training dataset 的增大而增大。