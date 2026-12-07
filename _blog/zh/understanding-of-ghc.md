---
layout: blog-post
lang: zh-Hans
translation_url: /blog/en/understanding-of-ghc/
date: 2026-12-6
excerpt: 从 residual update 的视角看 GHC 的组间读写，以及它与 ResNeXt 的 cardinality 维度之间的联系。
title: Understanding GHC
---


> This strategy exposes a new dimension, which we call “cardinality” (the size of the set of transformations), as an essential factor in addition to the dimensions of depth and width. (https://arxiv.org/abs/1611.05431)


本文将提供对于 [ghc](https://arxiv.org/abs/2611.31350) 的一些理解。

ghc 注意到 mhc 虽然维护多个hidden state 流，但是进入f的只有一个流 （<span markdown="0">\(H_t^{\mathrm{pre}}\in\mathbb{R}^{1\times n}\)</span> 将 <span markdown="0">\(n\)</span> 条残差流聚合为一个 <span markdown="0">\(c\)</span> 维输入，<span markdown="0">\(H_t^{\mathrm{post}}\in\mathbb{R}^{n\times 1}\)</span> 将 residual update 写回这 <span markdown="0">\(n\)</span> 条流），因此可以将进入f的流数提高到r维。这是一个非常直接且优雅的改进。但笔者认为这一改进带来的影响远不止于此，对这一改进的理解也非常值得探讨。

## residual update 本位视角

本节沿用苏剑林在《Attention Residuals 回忆录》中的推导，从每层写入残差流的增量 <span markdown="0">\(y_t\)</span> 出发，重新表述残差连接（[Attention Residuals 回忆录](https://www.kexue.fm/archives/11664))

从普通的 residual 说起：

$$x_t=x_{t-1}+f_t(x_{t-1})$$

记 <span markdown="0">\(y_t=f_t(x_{t-1})\)</span>，那么 <span markdown="0">\(x_t=x_{t-1}+y_t\)</span>，约定 <span markdown="0">\(y_0=x_0\)</span>，易得 <span markdown="0">\(x_t=y_0+y_1+\cdots+y_t\)</span>，于是它可以等价地写成

$$y_{t+1}=f_{t+1}(y_0+y_1+\cdots+y_t)$$

即从 <span markdown="0">\(y\)</span> 的视角看，Residuals 是将 <span markdown="0">\(y_0,y_1,\ldots,y_t\)</span> 等权求和作为 <span markdown="0">\(f_{t+1}\)</span> 的输入来得到 <span markdown="0">\(y_{t+1}\)</span>。

那么一个自然的推广就是换成加权求和：

$$y_{t+1}=f_{t+1}\!\left(\sum_{s=0}^{t}a_{t+1,s}y_s\right)\qquad\text{where }a_{t+1,s}\geq 0,\quad\sum_{s=0}^{t}a_{t+1,s}=1$$

这也是对 mhc and attention residuals 的理解。

但这一推导的意义不止于此，从神经网络来说，f的输入输出有更大的意义，f本质决定了模型的表征能力强弱。上式作为一种y本位，或者说 residual update 本位的表达，应该作为 residual 更本质的理解视角。本文对于ghc的推导也将从这一视角展开。

## residual update 视角下的 GHC

mHC 维护 n 条残差流，但每层的计算分支只接收一个由这些流加权聚合而成的输入。GHC 将 attention heads 或 FFN 的中间通道划分为 r 个计算组，每组分别从残差流中读入一个 c 维向量，并输出一个 c 维向量。

$$nc \xrightarrow{H_l^{\mathrm{pre}}} rc \xrightarrow{W_l^{\mathrm{in}}} M_1 \xrightarrow{\Phi_l} M_2 \xrightarrow{W_l^{\mathrm{out}}} rc \xrightarrow{(H_l^{\mathrm{post}})^\top} nc.$$


其中，nc 和 rc 分别表示 n 条残差流和 r 个计算组的总宽度

沿用上一节的思路，考察第 s 层的输出如何进入第 t+1 层的输入。将第 t 层的残差状态按行排成 <span markdown="0">\(X_t\in\mathbb R^{n\times c}\)</span>，将各组的输入和输出分别记为 <span markdown="0">\(U_t,Y_t\in\mathbb R^{r\times c}\)</span>。一层的计算可以写成


$$U_t=H_t^{\rm pre}X_{t-1},\qquad y_{t,g}=f_{t,g}(u_{t,g}),\qquad X_t=H_t^{\rm res}X_{t-1}+H_t^{\rm post}Y_t$$



记 <span markdown="0">\(R_{t:s}=H_t^{\mathrm{res}}\cdots H_s^{\mathrm{res}}\)</span>，并约定 <span markdown="0">\(R_{t:t+1}=I_n\)</span>。逐层展开残差状态，有

$$X_t=R_{t:1}X_0+\sum_{s=1}^{t}R_{t:s+1}H_s^{\rm post}Y_s$$

下一层读入的是 <span markdown="0">\(U_{t+1}=H_{t+1}^{\rm pre}X_t\)</span>，因此，第 <span markdown="0">\(s\)</span> 层的组输出 <span markdown="0">\(Y_s\)</span> 进入 <span markdown="0">\(U_{t+1}\)</span> 时，其系数为

$$A_{t+1,s}=\underbrace{H_{t+1}^{\rm pre}}_{r\times n}\underbrace{R_{t:s+1}}_{n\times n}\underbrace{H_s^{\rm post}}_{n\times r}\in\mathbb R^{r\times r}$$

从右向左读，三个因子依次对应第 <span markdown="0">\(s\)</span> 层的写入、中间各层的残差传递，以及第 <span markdown="0">\(t+1\)</span> 层的读入。当 <span markdown="0">\(r=1\)</span> 时，这个乘积退化为标量 <span markdown="0">\(a_{t+1,s}\)</span>。当每层有多个计算组时，<span markdown="0">\([A_{t+1,s}]_{g,h}\)</span> 给出第 <span markdown="0">\(s\)</span> 层第 <span markdown="0">\(h\)</span> 组的输出进入第 <span markdown="0">\(t+1\)</span> 层第 <span markdown="0">\(g\)</span> 组输入时的系数。即使中间各层均取 <span markdown="0">\(H_j^{\mathrm{res}}=I_n\)</span>，读写矩阵的乘积仍可具有非零的非对角元，从而形成跨组连接。


若各条残差流的初始状态均为同一个 embedding <span markdown="0">\(e\)</span>，即 <span markdown="0">\(X_0=\mathbf 1_n e\)</span>，记 <span markdown="0">\(\beta_{t+1}=H_{t+1}^{\mathrm{pre}}R_{t:1}\mathbf 1_n\)</span>。取 <span markdown="0">\(U_{t+1}\)</span> 的第 <span markdown="0">\(g\)</span> 行，即可将当前组的输出写成关于历史组输出的递推式：

$$y_{t+1,g}=f_{t+1,g}\!\left(\beta_{t+1,g}e+\sum_{s=1}^{t}\sum_{h=1}^{r}[A_{t+1,s}]_{g,h}\,y_{s,h}\right).$$

这正是 residual update 视角下的 ghc。

容易发现，当 <span markdown="0">\(r=1\)</span> 时，<span markdown="0">\(A\)</span> 为 <span markdown="0">\(1\times 1\)</span> 的标量。在mhc下，residual块的输出从一个残差流线性映射到c个残差流（<span markdown="0">\(H_{post}\)</span>），然后线性映射到c个残差流(<span markdown="0">\(H_{res}\)</span>)，然后再线性映射到一个残差流（<span markdown="0">\(H_{pre}\)</span>），这当然完全可以被一个标量吸收，不需要维护多个残差流。这也是 attention residual 的实现。这个例子也很好地证明了 residual update 本位视角是本质的。

## GHC 下跨h的信息交互带来更强的参数利用 



考虑历史层 <span markdown="0">\(s\)</span>。为便于比较，将 mHC 中 attention 或 FFN 输出投影的结果按计算组拆成 <span markdown="0">\(r\)</span> 项，记为 <span markdown="0">\(y_s=\sum_{h=1}^{r}z_{s,h}\)</span>，其中 <span markdown="0">\(z_{s,h}\)</span> 是第 <span markdown="0">\(h\)</span> 组参数对分支输出的贡献。在 mHC 的 residual update 展开中，第 <span markdown="0">\(s\)</span> 层进入后续层时对应一个标量系数 <span markdown="0">\(a_{t+1,s}\)</span>。因此，这些组的贡献在层间传递时共享同一个系数：

$$a_{t+1,s}y_s=\sum_{h=1}^{r}a_{t+1,s}z_{s,h}.$$

GHC 则保留各组的输出 <span markdown="0">\(y_{s,h}\)</span>。历史层 <span markdown="0">\(s\)</span> 对后续层第 <span markdown="0">\(g\)</span> 组输入的贡献为

$$[A_{t+1,s}Y_s]_{g,:}=\sum_{h=1}^{r}[A_{t+1,s}]_{g,h}\,y_{s,h}.$$

可以看到这里求和遍历了h从1到r，换言之，前序层的每一个组都可以进入后续层的某一个组。

这充分体现了GHC方案的特点：实现了层间不同组之间的交互。前序层的每一个组都可以进入后续层的某一个组，提高了参数利用。

## dimentions in neural network

ResNeXt 提出了 depth、width 之外的第三个架构维度：cardinality。笔者认为，GHC 可以理解为这一思想在语言模型残差架构中的进一步发展。

先区分这三个维度所描述的对象：
Depth：串行堆叠的计算层数
Width：表示或中间计算的通道宽度
Cardinality：并行 transformation 的数量


ResNeXt 将一个残差分支写成多个 transformation 的聚合：

$$F_t(x)=\sum_{g=1}^{r}f_{t,g}(x).$$

其中，<span markdown="0">\(r\)</span> 就是 cardinality。这里的关键是将计算组织成多个并行的 transformation。

再回到本文的 residual update 视角：

$$y_{t+1}=f_{t+1}\!\left(\sum_{s=0}^{t}a_{t+1,s}y_s\right)\qquad\text{where }a_{t+1,s}\geq 0,\quad\sum_{s=0}^{t}a_{t+1,s}=1$$ 

上式很好地揭示了 residual 的本质：层间注意力，或者说 depth-interaction。交互带来了更高的参数利用。基于此，attention residual and mhc 并没有带来新的维度；attention residual and mhc 只是引入了加权的层间交互，使模型能够选择性地利用不同深度的历史信息。

GHC 的核心改进在于 cardinality 维度：

$$y_{t+1,g}=f_{t+1,g}\!\left(\beta_{t+1,g}e+\sum_{s=1}^{t}\sum_{h=1}^{r}[A_{t+1,s}]_{g,h}\,y_{s,h}\right).$$

这里，每层有 <span markdown="0">\(r\)</span> 个并行的 transformation，因而 <span markdown="0">\(r\)</span> 对应着 ResNeXt 意义上的 cardinality。**cardinality 是完全正交于 depth and width 的维度，这是 ghc 区别于 mhc and attention residuals 的关键。**

并且，GHC 为每个计算组赋予了各自的残差读写权重。层间连接的系数矩阵 <span markdown="0">\(A_{t+1,s}\)</span>同时区分历史输出来自哪个组，和这个输出将被后续哪个组读取。

## 参考文献

1. Saining Xie et al. [Aggregated Residual Transformations for Deep Neural Networks](https://arxiv.org/abs/1611.05431). arXiv:1611.05431, 2016.
2. Zhenda Xie et al. [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880). arXiv:2512.24880, 2025.
3. Kimi Team. [Attention Residuals](https://arxiv.org/abs/2603.15031). arXiv:2603.15031, 2026.
4. Tianyu Li et al. [GHC: Expanding Residual Interfaces in Hyper-Connections](https://arxiv.org/abs/2611.31350). arXiv:2611.31350, 2026.
5. 苏剑林. [Attention Residuals 回忆录](https://www.kexue.fm/archives/11664). 科学空间.

## 引用本文

```bibtex
{% include citations/understanding-of-ghc.bib %}
```
