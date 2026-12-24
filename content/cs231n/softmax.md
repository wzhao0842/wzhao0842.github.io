+++
date = '2026-12-21T16:14:43-08:00'
draft = true
title = 'Softmax函数和gradient'
+++

1. [raw scores: c1, c2 .. cc]
2. [-np.max()]
3. [exp(c1), exp(c2)...]
4. [/np.sum()]
5. loss = -log(softmax[y[i]])

5: -softmax()

np.reshape