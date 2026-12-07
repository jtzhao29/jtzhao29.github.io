---
layout: blog-post
lang: en
translation_url: /blog/zh/understanding-of-ghc/
date: 2026-12-06
title: "Understanding GHC"
excerpt: "A residual-update perspective on how groups read and write in GHC, and how this relates to cardinality in ResNeXt."
---

> This strategy exposes a new dimension, which we call “cardinality” (the size of the set of transformations), as an essential factor in addition to the dimensions of depth and width. — [Xie et al., ResNeXt](https://arxiv.org/abs/1611.05431)

In this post I present my understanding of [Grouped Hyper-Connections (GHC)](https://arxiv.org/abs/2611.31350).

GHC starts from the observation that although mHC maintains multiple hidden-state streams, only one stream enters <span markdown="0">\(f\)</span>. The read matrix <span markdown="0">\(H_t^{\mathrm{pre}}\in\mathbb{R}^{1\times n}\)</span> aggregates <span markdown="0">\(n\)</span> residual streams into one <span markdown="0">\(c\)</span>-dimensional input, and the write matrix <span markdown="0">\(H_t^{\mathrm{post}}\in\mathbb{R}^{n\times 1}\)</span> writes the residual update back to those <span markdown="0">\(n\)</span> streams. GHC increases the number of streams entering the computation to <span markdown="0">\(r\)</span>. I find this a direct and elegant improvement. I also think its implications go further and deserve a closer look.

## A residual-update view

This section follows the derivation by Jianlin Su in [his retrospective on Attention Residuals](https://www.kexue.fm/archives/11664). The starting point is the update <span markdown="0">\(y_t\)</span> that each layer writes to the residual stream.

Start with an ordinary residual connection,

$$x_t=x_{t-1}+f_t(x_{t-1})$$

and write <span markdown="0">\(y_t=f_t(x_{t-1})\)</span> for the update at layer <span markdown="0">\(t\)</span>. Then <span markdown="0">\(x_t=x_{t-1}+y_t\)</span>. Setting <span markdown="0">\(y_0=x_0\)</span> gives <span markdown="0">\(x_t=y_0+\cdots+y_t\)</span>, so the next update is

$$y_{t+1}=f_{t+1}(y_0+y_1+\cdots+y_t)$$

Viewed in terms of <span markdown="0">\(y\)</span>, a residual connection sums <span markdown="0">\(y_0,y_1,\ldots,y_t\)</span> with equal weights and passes the result to <span markdown="0">\(f_{t+1}\)</span> to obtain <span markdown="0">\(y_{t+1}\)</span>.

A natural generalization is to use a weighted sum:

$$y_{t+1}=f_{t+1}\!\left(\sum_{s=0}^{t}a_{t+1,s}y_s\right)\qquad\text{where }a_{t+1,s}\geq 0,\quad\sum_{s=0}^{t}a_{t+1,s}=1$$

This also gives us a way to understand mHC and Attention Residuals (AttnRes).

The derivation has a broader significance. The inputs and outputs of <span markdown="0">\(f\)</span> matter because the transformation itself determines the model's representational capacity. I therefore regard the expression above, written in terms of <span markdown="0">\(y\)</span>, as a more fundamental way to understand residual connections. I use this residual-update perspective to derive the corresponding expression for GHC.

## GHC in terms of residual updates

In mHC, each layer maintains <span markdown="0">\(n\)</span> residual streams, but its computational branch receives a single weighted combination of those streams. GHC partitions the attention heads or the intermediate channels of an FFN into <span markdown="0">\(r\)</span> computational groups. Each group reads a <span markdown="0">\(c\)</span>-dimensional vector from the residual streams and produces a <span markdown="0">\(c\)</span>-dimensional output. The widths along the computational branch are

$$nc \xrightarrow{H_l^{\mathrm{pre}}} rc \xrightarrow{W_l^{\mathrm{in}}} M_1 \xrightarrow{\Phi_l} M_2 \xrightarrow{W_l^{\mathrm{out}}} rc \xrightarrow{(H_l^{\mathrm{post}})^\top} nc.$$

Here <span markdown="0">\(nc\)</span> is the total width of the <span markdown="0">\(n\)</span> residual streams, and <span markdown="0">\(rc\)</span> is the total width of the <span markdown="0">\(r\)</span> groups at their inputs and outputs.

How does an output at layer <span markdown="0">\(s\)</span> reach layer <span markdown="0">\(t+1\)</span>? Stack the streams at layer <span markdown="0">\(t\)</span> as the rows of <span markdown="0">\(X_t\in\mathbb R^{n\times c}\)</span> and the group inputs and outputs as the rows of <span markdown="0">\(U_t,Y_t\in\mathbb R^{r\times c}\)</span>. One layer computes

$$U_t=H_t^{\rm pre}X_{t-1},\qquad y_{t,g}=f_{t,g}(u_{t,g}),\qquad X_t=H_t^{\rm res}X_{t-1}+H_t^{\rm post}Y_t$$

Write <span markdown="0">\(R_{t:s}=H_t^{\mathrm{res}}\cdots H_s^{\mathrm{res}}\)</span>, with <span markdown="0">\(R_{t:t+1}=I_n\)</span>. Unrolling the recurrence gives

$$X_t=R_{t:1}X_0+\sum_{s=1}^{t}R_{t:s+1}H_s^{\rm post}Y_s$$

The next layer reads <span markdown="0">\(U_{t+1}=H_{t+1}^{\rm pre}X_t\)</span>. The coefficient of the historical output <span markdown="0">\(Y_s\)</span> in that input is therefore

$$A_{t+1,s}=\underbrace{H_{t+1}^{\rm pre}}_{r\times n}\underbrace{R_{t:s+1}}_{n\times n}\underbrace{H_s^{\rm post}}_{n\times r}\in\mathbb R^{r\times r}$$

Reading from right to left, the three factors describe the write at layer <span markdown="0">\(s\)</span>, transport through the intervening layers, and the read at layer <span markdown="0">\(t+1\)</span>. When <span markdown="0">\(r=1\)</span>, the product reduces to a scalar <span markdown="0">\(a_{t+1,s}\)</span>. With multiple groups, entry <span markdown="0">\([A_{t+1,s}]_{g,h}\)</span> gives the weight with which group <span markdown="0">\(h\)</span> at layer <span markdown="0">\(s\)</span> contributes to the input of group <span markdown="0">\(g\)</span> at layer <span markdown="0">\(t+1\)</span>. Even if every intervening <span markdown="0">\(H_j^{\mathrm{res}}\)</span> is the identity, the product of the read and write matrices can have nonzero off-diagonal entries.

Suppose all streams start from the same embedding <span markdown="0">\(e\)</span>, so that <span markdown="0">\(X_0=\mathbf 1_n e\)</span>. Let <span markdown="0">\(\beta_{t+1}=H_{t+1}^{\mathrm{pre}}R_{t:1}\mathbf 1_n\)</span>. Taking row <span markdown="0">\(g\)</span> of <span markdown="0">\(U_{t+1}\)</span> gives the GHC recurrence in terms of residual updates:

$$y_{t+1,g}=f_{t+1,g}\!\left(\beta_{t+1,g}e+\sum_{s=1}^{t}\sum_{h=1}^{r}[A_{t+1,s}]_{g,h}\,y_{s,h}\right).$$

This is GHC from the residual-update perspective.

When <span markdown="0">\(r=1\)</span>, <span markdown="0">\(A\)</span> reduces to a single scalar. In mHC, the residual block output is mapped linearly from one stream to <span markdown="0">\(c\)</span> streams by <span markdown="0">\(H_{\mathrm{post}}\)</span>, from <span markdown="0">\(c\)</span> streams to <span markdown="0">\(c\)</span> streams by <span markdown="0">\(H_{\mathrm{res}}\)</span>, and back to one stream by <span markdown="0">\(H_{\mathrm{pre}}\)</span>. The composition can be absorbed into a scalar, removing the need to maintain multiple residual streams in this formulation. This is also how Attention Residuals operates. The example shows why the residual-update perspective is fundamental.

## Cross-group interactions in GHC improve parameter utilization

Consider a historical layer <span markdown="0">\(s\)</span>. For comparison, decompose the output projection of an mHC attention or FFN branch into <span markdown="0">\(r\)</span> contributions, <span markdown="0">\(y_s=\sum_{h=1}^{r}z_{s,h}\)</span>, where <span markdown="0">\(z_{s,h}\)</span> is the contribution from the parameters in group <span markdown="0">\(h\)</span>. All of these contributions share a single coefficient when a later layer reads them:

$$a_{t+1,s}y_s=\sum_{h=1}^{r}a_{t+1,s}z_{s,h}.$$

GHC retains the individual group outputs <span markdown="0">\(y_{s,h}\)</span>. The contribution of layer <span markdown="0">\(s\)</span> to the input of group <span markdown="0">\(g\)</span> at layer <span markdown="0">\(t+1\)</span> is

$$[A_{t+1,s}Y_s]_{g,:}=\sum_{h=1}^{r}[A_{t+1,s}]_{g,h}\,y_{s,h}.$$

The sum runs over <span markdown="0">\(h\)</span> from 1 to <span markdown="0">\(r\)</span>, so every group in an earlier layer can contribute to a group in a later layer.

This is a defining feature of GHC. By allowing groups in different layers to interact, GHC makes better use of the model's parameters.

## Dimensions of a neural network

ResNeXt identified cardinality as an architectural dimension alongside depth and width. I see GHC as a development of this idea in the residual architecture of language models.

The three dimensions describe different aspects of the architecture.

- **Depth** counts the computational layers applied in sequence.
- **Width** measures the number of channels in a representation or intermediate computation.
- **Cardinality** counts the transformations applied in parallel.

In ResNeXt, the residual branch aggregates several transformations of a common input:

$$F_t(x)=\sum_{g=1}^{r}f_{t,g}(x).$$

The number of parallel transformations <span markdown="0">\(r\)</span> is the cardinality. The key is to organize the computation into several parallel transformations.

Now return to the weighted residual-update equation:

$$y_{t+1}=f_{t+1}\!\left(\sum_{s=0}^{t}a_{t+1,s}y_s\right)\qquad\text{where }a_{t+1,s}\geq 0,\quad\sum_{s=0}^{t}a_{t+1,s}=1$$

The equation captures what I see as the essence of residual connections: attention across layers, or interaction along depth. This interaction improves parameter utilization. In this sense, AttnRes and mHC introduce weighted interactions across layers, allowing the model to draw selectively on information from different depths without adding a new architectural dimension.

The central improvement in GHC lies along the cardinality dimension:

$$y_{t+1,g}=f_{t+1,g}\!\left(\beta_{t+1,g}e+\sum_{s=1}^{t}\sum_{h=1}^{r}[A_{t+1,s}]_{g,h}\,y_{s,h}\right).$$

Each layer has <span markdown="0">\(r\)</span> parallel transformations, so <span markdown="0">\(r\)</span> corresponds to cardinality in the ResNeXt sense. **Cardinality is a dimension entirely orthogonal to depth and width. This is the key distinction between GHC and both mHC and Attention Residuals.**

GHC also gives each transformation its own residual read and write weights. The matrix <span markdown="0">\(A_{t+1,s}\)</span> therefore distinguishes both the group that produced a historical output and the group that will use it.

## References

1. Saining Xie et al. [Aggregated Residual Transformations for Deep Neural Networks](https://arxiv.org/abs/1611.05431). arXiv:1611.05431, 2016.
2. Zhenda Xie et al. [mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880). arXiv:2512.24880, 2025.
3. Kimi Team. [Attention Residuals](https://arxiv.org/abs/2603.15031). arXiv:2603.15031, 2026.
4. Tianyu Li et al. [GHC: Expanding Residual Interfaces in Hyper-Connections](https://arxiv.org/abs/2611.31350). arXiv:2611.31350, 2026.
5. 苏剑林. [Attention Residuals 回忆录](https://www.kexue.fm/archives/11664). 科学空间.

## Cite this post

```bibtex
{% include citations/understanding-of-ghc.bib %}
```
